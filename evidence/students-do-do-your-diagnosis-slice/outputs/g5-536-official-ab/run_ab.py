"""Compare #536 switches one at a time with the merged #521 baseline."""

import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys


def read_run(path, warmup):
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    if summary["timed_out"]:
        raise ValueError(f"{path} timed out before the requested stop")
    metrics = [json.loads(line) for line in (path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    steps = [row for row in metrics if row["step"] > warmup and "perf/step_ms" in row]
    if not steps:
        raise ValueError(f"{path} has no post-warmup training steps")
    timing = [row["perf/step_ms"] for row in steps]
    return manifest, steps, {
        "median_step_ms": statistics.median(timing),
        "scored_tokens_per_second": 1000 * sum(row["train/scored_tokens"] for row in steps) / sum(timing),
        "peak_gpu_alloc_gib": max(row["perf/peak_gpu_alloc_gib"] for row in steps),
        "backbone_positions": sum(row["perf/backbone_positions"] for row in steps),
        "final_model_sha256": summary["final_model_sha256"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trainer", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--attention", choices=("sdpa", "flash", "both"), default="both")
    parser.add_argument("trainer_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    common = args.trainer_args
    if common and common[0] == "--":
        common = common[1:]
    for flag in ("--out", "--sparse-experts", "--global-attention", "--trim-padding", "--consolidate-step-checks"):
        if any(arg == flag or arg.startswith(f"{flag}=") for arg in common):
            parser.error(f"The A/B runner controls {flag}")
    args.output.mkdir(parents=True, exist_ok=False)
    backends = ("sdpa", "flash") if args.attention == "both" else (args.attention,)
    variants = {
        "baseline": [],
        "checks": ["--consolidate-step-checks"],
        "sparse": ["--sparse-experts"],
        **{name: ["--global-attention", name] for name in backends},
    }
    report = {}
    manifest_keys = (
        "config", "artifacts", "train_sha256", "heldout_sha256", "heldout_sources_sha256",
        "heldout_checksum_sha256", "heldout_provenance", "sources", "device", "gpu", "torch",
    )
    step_keys = ("step", "train/scored_tokens", "train/utf8_bytes", "train/input_positions")
    for name, flags in variants.items():
        run = args.output / name
        command = [sys.executable, str(args.trainer), *common, *flags, "--out", str(run)]
        (args.output / f"{name}.command.json").write_text(json.dumps(command, indent=2), encoding="utf-8")
        with (args.output / f"{name}.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            report[name] = {"status": "failed", "returncode": result.returncode}
        else:
            manifest, steps, summary = read_run(run, args.warmup)
            signature = [manifest[key] for key in manifest_keys]
            step_signature = [[row[key] for key in step_keys] for row in steps]
            if name == "baseline":
                baseline_signature, baseline_steps = signature, step_signature
            if signature != baseline_signature or step_signature != baseline_steps:
                raise ValueError(f"{name} changed shared settings or sampled workload")
            baseline_ms = summary["median_step_ms"] if name == "baseline" else report["baseline"]["median_step_ms"]
            summary["before_div_after"] = baseline_ms / summary["median_step_ms"]
            summary["loss_trace_matches_baseline"] = (
                (run / "losses.txt").read_bytes() == (args.output / "baseline/losses.txt").read_bytes()
            )
            baseline_hash = (
                summary["final_model_sha256"] if name == "baseline"
                else report["baseline"]["final_model_sha256"]
            )
            summary["final_model_matches_baseline"] = summary["final_model_sha256"] == baseline_hash
            report[name] = summary
        (args.output / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(name, json.dumps(report[name]), flush=True)
        if name == "baseline" and result.returncode:
            return result.returncode
    return int(any(entry.get("status") == "failed" for entry in report.values()))


if __name__ == "__main__":
    sys.exit(main())
