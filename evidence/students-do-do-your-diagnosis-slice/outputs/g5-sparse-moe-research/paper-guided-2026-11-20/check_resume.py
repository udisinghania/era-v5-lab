"""Real explicit-backward trainer: step 10 checkpoint to step 20 exact resume."""

import argparse
import json
import os
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    args = parser.parse_args()
    root = args.experiment.resolve()
    template = json.loads((root / "explicit_backward-0.command.json").read_text(encoding="utf8"))
    segment, resumed = root / "resume-segment", root / "resumed"
    assert not segment.exists() and not resumed.exists()
    first = [part for part in template if part != "--no-checkpoint"]
    first[first.index("--out") + 1] = str(segment)
    first += ["--stop-after", "10"]
    second = list(template)
    second[second.index("--out") + 1] = str(resumed)
    second += ["--resume", str(segment / "checkpoint.pt")]
    env = os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    for label, command in (("resume-segment", first), ("resumed", second)):
        (root / (label + ".command.json")).write_text(json.dumps(command, indent=2), encoding="utf8")
        with (root / (label + ".log")).open("w", encoding="utf8") as stream:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=env)
        if result.returncode:
            raise RuntimeError((root / (label + ".log")).read_text(encoding="utf8")[-5000:])
    baseline = root / "explicit_backward-0"
    expected = json.loads((baseline / "summary.json").read_text(encoding="utf8"))
    actual = json.loads((resumed / "summary.json").read_text(encoding="utf8"))
    report = {"loss_trace_byte_identical": (baseline / "losses.txt").read_bytes() == (resumed / "losses.txt").read_bytes(),
              "total_loss_trace_byte_identical": (baseline / "total_losses.txt").read_bytes() == (resumed / "total_losses.txt").read_bytes(),
              "final_model_sha256_identical": expected["final_model_sha256"] == actual["final_model_sha256"],
              "split_step": 10, "total_steps": 20,
              "checkpoint_bytes": (segment / "checkpoint.pt").stat().st_size}
    (root / "resume_verification.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    assert report["loss_trace_byte_identical"] and report["total_loss_trace_byte_identical"] and report["final_model_sha256_identical"]
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
