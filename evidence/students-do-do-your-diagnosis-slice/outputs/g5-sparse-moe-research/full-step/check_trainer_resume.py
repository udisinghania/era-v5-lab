"""Exercise the real trainer's optimizer/RNG/sampler checkpoint path separately."""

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
    command = json.loads((root / "bucketed-0.command.json").read_text(encoding="utf8"))
    total = int(command[command.index("--smoke-steps") + 1])
    env = os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               CUBLAS_WORKSPACE_CONFIG=":4096:8", G5_DOCUMENT_CACHE_DIR=str(root / "window-cache"))
    segment = root / "resume-segment"
    resumed = root / "resumed"
    assert not segment.exists() and not resumed.exists()
    first = [c for c in command if c != "--no-checkpoint"]
    first[first.index("--out") + 1] = str(segment)
    first += ["--stop-after", str(total // 2)]
    second = list(command)
    second[second.index("--out") + 1] = str(resumed)
    second += ["--resume", str(segment / "checkpoint.pt")]
    for name, cmd in (("resume-segment", first), ("resumed", second)):
        (root / (name + ".command.json")).write_text(json.dumps(cmd, indent=2), encoding="utf8")
        with (root / (name + ".log")).open("w", encoding="utf8") as stream:
            result = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, env=env)
        if result.returncode:
            raise RuntimeError((root / (name + ".log")).read_text(encoding="utf8")[-4000:])
    expected = json.loads((root / "bucketed-0/summary.json").read_text(encoding="utf8"))
    actual = json.loads((resumed / "summary.json").read_text(encoding="utf8"))
    reference_losses = (root / "bucketed-0/losses.txt").read_bytes()
    proof = {
        "loss_trace_byte_identical": reference_losses == (resumed / "losses.txt").read_bytes(),
        "final_model_sha256_identical": expected["final_model_sha256"] == actual["final_model_sha256"],
        "total_loss_trace_byte_identical": (root / "bucketed-0/total_losses.txt").read_bytes() == (resumed / "total_losses.txt").read_bytes(),
        "split_step": total // 2, "total_steps": total,
        "checkpoint_bytes": (segment / "checkpoint.pt").stat().st_size,
    }
    (root / "resume_verification.json").write_text(json.dumps(proof, indent=2), encoding="utf8")
    assert all(proof[k] for k in ("loss_trace_byte_identical", "final_model_sha256_identical", "total_loss_trace_byte_identical"))
    print(json.dumps(proof, indent=2), flush=True)


if __name__ == "__main__":
    main()
