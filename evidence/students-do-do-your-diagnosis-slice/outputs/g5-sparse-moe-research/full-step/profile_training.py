"""CPU operator profile of one warmed step in the real experimental trainer.

Windows in this environment has CPU-only torch.profiler support. This records
host operator activity, not GPU kernel durations, occupancy or a new speed ratio.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import run_integrated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--variant", choices=["dense", "bucketed"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.experiment.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    command = json.loads((root / f"{args.variant}-0.command.json").read_text(encoding="utf8"))
    command[command.index("--out") + 1] = str(args.output.resolve() / "run")
    command += ["--stop-after", "7"]
    assert "--no-checkpoint" in command
    harness = Path(command[command.index("--harness") + 1])
    sys.path.insert(0, str(harness))
    import train_week2 as trainer

    supported = torch.profiler.supported_activities()
    build = trainer.build_optimizer
    state = {"step": 0, "profile": None, "results": None}

    def finish_profile():
        profiler = state["profile"]
        if profiler is None:
            return
        torch.cuda.synchronize()
        profiler.__exit__(None, None, None)
        rows = [{"operator": event.key, "calls": event.count,
                 "self_cpu_ms": event.self_cpu_time_total / 1000,
                 "inclusive_cpu_ms": event.cpu_time_total / 1000}
                for event in profiler.key_averages()]
        rows.sort(key=lambda row: row["self_cpu_ms"], reverse=True)
        result = {
            "variant": args.variant, "profiled_step": 6,
            "activities": [str(activity) for activity in supported],
            "gpu_kernel_timings_available": torch.profiler.ProfilerActivity.CUDA in supported,
            "note": "Instrumented CPU operator activity only; do not compare profiler wall times with unprofiled A/B step times.",
            "operators": rows, "command": command,
            "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
        (args.output / "operators.json").write_text(json.dumps(result, indent=2), encoding="utf8")
        state["profile"] = None
        state["results"] = result

    def instrumented_build(*a, **kw):
        optimizer = build(*a, **kw)
        zero = optimizer.zero_grad

        def zero_with_profile(*a, **kw):
            state["step"] += 1
            if state["step"] == 7:
                finish_profile()
            if state["step"] == 6:
                profiler = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=False, with_stack=False)
                profiler.__enter__()
                state["profile"] = profiler
            return zero(*a, **kw)

        optimizer.zero_grad = zero_with_profile
        return optimizer

    trainer.build_optimizer = instrumented_build
    os.environ["G5_DOCUMENT_CACHE_DIR"] = str(root / "window-cache")
    (args.output / "command.json").write_text(json.dumps(command, indent=2), encoding="utf8")
    sys.argv = command[1:]
    try:
        run_integrated.main()
    finally:
        finish_profile()
    print(json.dumps({"variant": args.variant, "top_self_cpu_operators": state["results"]["operators"][:12]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
