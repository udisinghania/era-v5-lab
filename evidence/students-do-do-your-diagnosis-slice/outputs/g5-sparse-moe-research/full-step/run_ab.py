"""Run independent full-trainer A/B subprocesses; never edit the reference tree."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def choose_documents(path, minimum, maximum, count, seed):
    rng = random.Random(seed)
    selected, eligible = [], 0
    with path.open(encoding="utf8") as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line)
            text = row["text"]
            size = len(text.encode("utf8"))
            if not minimum <= size <= maximum:
                continue
            eligible += 1
            item = {"id": "local-" + str(line_number), "text": text}
            if len(selected) < count:
                selected.append(item)
            else:
                index = rng.randrange(eligible)
                if index < count:
                    selected[index] = item
    if len(selected) != count:
        raise ValueError("Not enough eligible documents")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-team", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    team, pilot, out = args.reference_team.resolve(), args.pilot.resolve(), args.output.resolve()
    harness = team / "harness"
    initial_sources = {str(p.relative_to(team)): sha(p) for p in sorted(harness.rglob("*.py"))}
    data = out / "inputs"
    data.mkdir()
    for source, destination, lo, hi, count in (
        ("train.jsonl", "train.jsonl", 1024, 16384, 128),
        ("validation.jsonl", "heldout.jsonl", 256, 2048, 8),
    ):
        rows = choose_documents(pilot / source, lo, hi, count, 1234)
        (data / destination).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8")
    resolution = data / "micro2.yaml"
    resolution.write_text("# Local timing experiment; not a baseline decision.\nrun:\n  micro_batch_size: 2\n", encoding="utf8")
    env = os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               CUBLAS_WORKSPACE_CONFIG=":4096:8", G5_DOCUMENT_CACHE_DIR=str(out / "window-cache"))
    report = {
        "scope": "LOCAL_FULL_TRAINER_AB_NOT_AN_OFFICIAL_T2_RESULT",
        "reference_sources": initial_sources,
        "candidate_sha256": sha(HERE.parent / "bench_sparse_moe.py"),
        "launcher_sha256": sha(HERE / "run_integrated.py"),
        "inputs": {str(p): sha(p) for p in [data / "train.jsonl", data / "heldout.jsonl", pilot / "artifacts/tokenizer_v0.json", pilot / "artifacts/raw_table_v0_P32.npz"]},
        "steps": args.steps, "warmup_steps_excluded": 5, "seq_len": args.seq_len,
        "repeats": args.repeats, "seed": 1234, "global_batch": 8, "micro_batch": 2,
        "runs": [],
    }
    for repetition in range(args.repeats):
        order = ("dense", "bucketed") if repetition % 2 == 0 else ("bucketed", "dense")
        for variant in order:
            destination = out / f"{variant}-{repetition}"
            command = [sys.executable, str(HERE / "run_integrated.py"), "--harness", str(harness),
                       "--expert-path", variant, "--config", str(team / "configs/arms/exp2_muon.yaml"),
                       "--runtime", str(team / "configs/runtime.yaml"), "--resolution", str(resolution),
                       "--tokenizer", str(pilot / "artifacts/tokenizer_v0.json"), "--byte-table", str(pilot / "artifacts/raw_table_v0_P32.npz"),
                       "--train-data", str(data / "train.jsonl"), "--heldout-data", str(data / "heldout.jsonl"),
                       "--device", "cuda", "--seed", "1234", "--smoke", "--smoke-steps", str(args.steps),
                       "--smoke-seq-len", str(args.seq_len), "--no-checkpoint", "--out", str(destination)]
            log = out / f"{variant}-{repetition}.log"
            (out / f"{variant}-{repetition}.command.json").write_text(json.dumps(command, indent=2), encoding="utf8")
            started = time.perf_counter()
            with log.open("w", encoding="utf8") as stream:
                process = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=env)
            if process.returncode:
                print(log.read_text(encoding="utf8")[-6000:], flush=True)
                raise RuntimeError(f"{variant} failed: {log}")
            rows = [json.loads(line) for line in (destination / "metrics.jsonl").read_text(encoding="utf8").splitlines()]
            steps = [r for r in rows if r.get("step", 0) > 0 and "perf/step_ms" in r]
            timed = [r for r in steps if r["step"] > 5]
            summary = json.loads((destination / "summary.json").read_text(encoding="utf8"))
            manifest = json.loads((destination / "manifest.json").read_text(encoding="utf8"))
            assert len(steps) == args.steps and not summary["timed_out"]
            record = {"variant": variant, "repetition": repetition,
                      "median_step_ms": statistics.median(r["perf/step_ms"] for r in timed),
                      "scored_tokens_per_second": sum(r["train/scored_tokens"] for r in timed) / sum(r["perf/step_ms"] / 1000 for r in timed),
                      "step_times_ms": [r["perf/step_ms"] for r in timed],
                      "max_reported_allocated_gib": max(r["gpu_alloc_gb"] for r in steps),
                      "subprocess_wall_seconds": time.perf_counter() - started,
                      "initial_val_bpb": rows[0]["val/bpb"], "final_val_bpb": steps[-1]["val/bpb"],
                      "loss_trace_sha256": sha(destination / "losses.txt"),
                      "final_model_sha256": summary["final_model_sha256"],
                      "manifest_identity": manifest["identity_sha256"], "gpu": manifest["gpu"],
                      "first_ce": summary["first_ce"], "last_ce": summary["last_ce"]}
            report["runs"].append(record)
            print(variant, repetition, "median_step_ms", round(record["median_step_ms"], 3), "final_ce", round(record["last_ce"], 6), flush=True)
            (out / "results.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    medians = {v: statistics.median(r["median_step_ms"] for r in report["runs"] if r["variant"] == v) for v in ("dense", "bucketed")}
    report["aggregate"] = {"median_of_run_medians_ms": medians,
        "dense_div_bucketed": medians["dense"] / medians["bucketed"],
        "step_time_reduction_percent": 100 * (1 - medians["bucketed"] / medians["dense"])}
    report["within_variant_bitwise_repeat"] = {}
    for variant in medians:
        runs = [r for r in report["runs"] if r["variant"] == variant]
        report["within_variant_bitwise_repeat"][variant] = {
            "loss_trace": len({r["loss_trace_sha256"] for r in runs}) == 1,
            "final_model": len({r["final_model_sha256"] for r in runs}) == 1}
    report["reference_sources_unchanged"] = initial_sources == {str(p.relative_to(team)): sha(p) for p in sorted(harness.rglob("*.py"))}
    assert report["reference_sources_unchanged"]
    (out / "results.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report["aggregate"], indent=2), flush=True)
    print("Repeat checks", report["within_variant_bitwise_repeat"], flush=True)


if __name__ == "__main__":
    main()
