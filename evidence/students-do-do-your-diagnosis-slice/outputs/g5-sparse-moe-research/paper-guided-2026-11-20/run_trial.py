"""Three-path local launcher; never modifies the pinned source or G5 checkout."""

import argparse
import hashlib
import importlib.util
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def load_original_research():
    path = Path(__file__).resolve().parents[1] / "bench_sparse_moe.py"
    spec = importlib.util.spec_from_file_location("original_sparse", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--harness", type=Path, required=True)
    parser.add_argument("--expert-path", choices=["dense", "padded_autograd", "explicit_backward"], required=True)
    args, remaining = parser.parse_known_args()
    sys.path.insert(0, str(args.harness.resolve()))
    import week2.model as model
    import train_week2 as trainer
    import explicit_experts

    original, original_file = load_original_research()
    if args.expert_path == "explicit_backward":
        model.MoE = explicit_experts.candidate_type(model.MoE)
    elif args.expert_path == "padded_autograd":
        candidate = original.candidate_type(model.MoE)

        class PaddedMoE(candidate):
            def __init__(self, spec):
                super().__init__(spec, "sparse_padded")

        model.MoE = PaddedMoE
    resolve = trainer.resolve_run_config

    def resolved(*a, **kw):
        cfg = resolve(*a, **kw)
        cfg["provenance"]["paper_guided_research"] = {
            "scope": "LOCAL_EXPERIMENT_NOT_AN_OFFICIAL_RESULT", "path": args.expert_path,
            "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                [Path(__file__), Path(explicit_experts.__file__), original_file]},
        }
        return cfg

    trainer.resolve_run_config = resolved
    sys.argv = [str(args.harness / "train_week2.py"), *remaining]
    trainer.main()


if __name__ == "__main__":
    main()
