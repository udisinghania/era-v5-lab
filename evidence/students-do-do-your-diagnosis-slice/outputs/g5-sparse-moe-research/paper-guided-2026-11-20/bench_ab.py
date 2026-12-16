"""Matched three-path full-step experiment, including genuine peak allocation."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous-experiment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    root = args.output.resolve()
    template = read(args.previous_experiment / "dense-0.command.json")
    env = os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", CUBLAS_WORKSPACE_CONFIG=":4096:8", G5_DOCUMENT_CACHE_DIR=str(args.previous_experiment.resolve() / "window-cache"))
    variants = ["dense", "padded_autograd", "explicit_backward"]
    report = {"scope": "LOCAL_T2_WIDTH_CONTEXT512_NOT_OFFICIAL_T2", "seed": 1234,
              "warmup_steps_excluded": 5, "training_steps": 20, "runs": [],
              "source_hashes": {str(p.relative_to(HERE)): sha(p) for p in sorted((HERE / "reference/harness").rglob("*.py"))},
              "candidate_sha256": sha(HERE / "explicit_experts.py"),
              "peak_definition": "Maximum CUDA allocated bytes over each entire training step, including resident model/optimizer; peak counter reset before timing. Evaluation excluded. Not reserved memory or nvidia-smi usage."}
    for repetition in range(args.repeats):
        # Rotate order so each path gets one first, middle and last placement.
        order = variants[repetition % 3:] + variants[:repetition % 3]
        for variant in order:
            folder = root / f"{variant}-{repetition}"
            command = list(template)
            command[0], command[1] = sys.executable, str(HERE / "run_trial.py")
            command[command.index("--harness") + 1] = str(HERE / "reference/harness")
            command[command.index("--expert-path") + 1] = variant
            command[command.index("--out") + 1] = str(folder)
            (root / f"{variant}-{repetition}.command.json").write_text(json.dumps(command, indent=2), encoding="utf8")
            with (root / f"{variant}-{repetition}.log").open("w", encoding="utf8") as stream:
                result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=env)
            if result.returncode:
                raise RuntimeError((root / f"{variant}-{repetition}.log").read_text(encoding="utf8")[-5000:])
            rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_text(encoding="utf8").splitlines()]
            all_steps = [r for r in rows if "perf/step_ms" in r]
            timed = [r for r in all_steps if r["step"] > 5]
            summary = read(folder / "summary.json")
            assert len(all_steps) == 20 and not summary["timed_out"]
            record = {"variant": variant, "repetition": repetition,
                "median_step_ms": statistics.median(r["perf/step_ms"] for r in timed),
                "scored_tokens_per_second": sum(r["train/scored_tokens"] for r in timed) / sum(r["perf/step_ms"] / 1000 for r in timed),
                "peak_allocated_gib": max(r["perf/peak_allocated_gib"] for r in timed),
                "all_step_peak_allocated_gib": max(r["perf/peak_allocated_gib"] for r in all_steps),
                "loss_trace_sha256": sha(folder / "losses.txt"), "final_model_sha256": summary["final_model_sha256"],
                "last_ce": summary["last_ce"], "last_val_bpb": all_steps[-1]["val/bpb"],
                "timed_step_ms": [r["perf/step_ms"] for r in timed],
                "timed_scored_tokens": [r["train/scored_tokens"] for r in timed],
                "timed_peak_allocated_gib": [r["perf/peak_allocated_gib"] for r in timed]}
            report["runs"].append(record)
            (root / "results.json").write_text(json.dumps(report, indent=2), encoding="utf8")
            print(variant, repetition, f"{record['median_step_ms']:.2f} ms", f"{record['scored_tokens_per_second']:.2f} scored/s", f"peak {record['peak_allocated_gib']:.3f} GiB", flush=True)
    aggregate = {}
    for variant in variants:
        runs = [r for r in report["runs"] if r["variant"] == variant]
        aggregate[variant] = {
            "median_step_ms": statistics.median(r["median_step_ms"] for r in runs),
            "median_scored_tokens_per_second": statistics.median(r["scored_tokens_per_second"] for r in runs),
            "max_peak_allocated_gib": max(r["peak_allocated_gib"] for r in runs),
            "loss_trace_repeats_bitwise": len({r["loss_trace_sha256"] for r in runs}) == 1,
            "final_model_repeats_bitwise": len({r["final_model_sha256"] for r in runs}) == 1,
        }
    for variant in variants:
        aggregate[variant]["dense_div_candidate_step_time"] = aggregate["dense"]["median_step_ms"] / aggregate[variant]["median_step_ms"]
    report["aggregate"] = aggregate
    report["reference_sources_unchanged_during_runs"] = report["source_hashes"] == {str(p.relative_to(HERE)): sha(p) for p in sorted((HERE / "reference/harness").rglob("*.py"))}
    assert report["reference_sources_unchanged_during_runs"]
    (root / "results.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(aggregate, indent=2), flush=True)


if __name__ == "__main__":
    main()
