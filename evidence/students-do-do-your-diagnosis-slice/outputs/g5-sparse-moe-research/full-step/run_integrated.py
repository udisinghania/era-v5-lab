"""Isolated experimental launcher; imports the unchanged final #536 trainer."""

import argparse
import hashlib
import importlib.util
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def research_module():
    path = Path(__file__).resolve().parents[1] / "bench_sparse_moe.py"
    spec = importlib.util.spec_from_file_location("sparse_research", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--harness", type=Path, required=True)
    parser.add_argument("--expert-path", choices=["dense", "bucketed"], required=True)
    args, remaining = parser.parse_known_args()
    harness = args.harness.resolve()
    sys.path.insert(0, str(harness))
    import week2.model as model
    import train_week2 as trainer

    research, candidate_file = research_module()
    if args.expert_path == "bucketed":
        candidate = research.candidate_type(model.MoE)

        class BucketedMoE(candidate):
            def __init__(self, spec):
                if spec["moe"]["bias"]:
                    raise ValueError("This research candidate only supports bias-free experts")
                super().__init__(spec, "sparse_bucketed")

        model.MoE = BucketedMoE

    # Bind the experimental path to manifest/checkpoint identity. An original
    # trainer checkpoint cannot silently resume with a different research path.
    resolve = trainer.resolve_run_config

    def resolve_with_research_identity(*a, **kw):
        cfg = resolve(*a, **kw)
        cfg["provenance"]["research_execution"] = {
            "expert_path": args.expert_path,
            "launcher_sha256": file_hash(__file__),
            "candidate_sha256": file_hash(candidate_file),
            "scope": "LOCAL_EXPERIMENT_NOT_A_TSAI_RESULT",
        }
        return cfg

    trainer.resolve_run_config = resolve_with_research_identity
    sys.argv = [str(harness / "train_week2.py"), *remaining]
    trainer.main()


if __name__ == "__main__":
    main()
