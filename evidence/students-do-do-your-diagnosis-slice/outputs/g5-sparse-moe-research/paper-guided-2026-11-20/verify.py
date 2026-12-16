"""Gradcheck plus CPU/BF16 output and gradient checks before timing."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from explicit_experts import ExplicitExperts, candidate_type
from run_trial import load_original_research


def error(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-12))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harness", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.harness.resolve()))
    from week2.model import MoE
    torch.set_num_threads(1)
    torch.manual_seed(1234)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    # Independent finite-difference test of the custom backward, with routing
    # fixed so top-k boundaries do not confound differentiation.
    tensors = [torch.randn(3, 4, dtype=torch.double, requires_grad=True),
               torch.rand(3, 2, dtype=torch.double, requires_grad=True)]
    choice = torch.tensor([[0, 1], [1, 2], [0, 2]])
    active = torch.tensor([True, True, False])
    weights = [torch.randn(shape, dtype=torch.double, requires_grad=True) for shape in [(3, 5, 4), (3, 5, 4), (3, 4, 5)]]
    passed = torch.autograd.gradcheck(lambda x, gates, wg, wu, wd: ExplicitExperts.apply(x, gates, choice, active, wg, wu, wd), (*tensors, *weights))
    report = {"double_precision_fixed_route_gradcheck": passed, "cases": []}
    candidate = candidate_type(MoE)
    original, _ = load_original_research()
    padded = original.candidate_type(MoE)
    spec = {"n_embd": 32, "moe": {"ffn_hidden": 48, "num_experts": 4, "top_k": 2, "num_shared": 1, "bias": False}}
    for device in ("cpu", "cuda"):
        for mode in ("mixed_padding", "all_padding", "collapsed_routes"):
            torch.manual_seed(1234)
            base = MoE(spec).to(device)
            x = torch.randn(2, 19, 32, device=device)
            valid = torch.ones(2, 19, dtype=torch.bool, device=device)
            valid[1, -5:] = False
            if mode == "all_padding":
                valid.zero_()
            if mode == "collapsed_routes":
                with torch.no_grad():
                    base.router.weight.zero_()
                    base.router.weight[:, 0] = torch.arange(4, device=device)
                    x[..., 0] = 1
            target = torch.randn_like(x)
            models = {"dense": base, "padded_autograd": padded(spec, "sparse_padded").to(device), "explicit_backward": candidate(spec).to(device)}
            for model in models.values():
                model.load_state_dict(base.state_dict())
            expected = None
            for name, model in models.items():
                inputs = x.clone().requires_grad_()
                with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                    output = model(inputs, valid)
                    loss = (output * target).sum()
                loss.backward()
                assert all(p.grad is not None for p in model.parameters())
                grads = torch.cat([p.grad.flatten() for p in model.parameters()])
                assert torch.isfinite(grads).all() and torch.isfinite(output).all()
                values = (output.detach(), inputs.grad, grads)
                if name == "dense":
                    expected = values
                errors = {label: error(a, b) for label, a, b in zip(("output", "input_gradient", "parameter_gradient"), values, expected)}
                tolerance = 1e-5 if device == "cpu" else 1e-2
                assert max(errors.values()) <= tolerance, (device, mode, name, errors)
                report["cases"].append({"device": device, "case": mode, "path": name, "relative_l2_errors": errors, "tolerance": tolerance})
    args.output.write_text(json.dumps(report, indent=2), encoding="utf8")
    print("Gradcheck and all CPU/BF16 primitive output/gradient comparisons passed", flush=True)


if __name__ == "__main__":
    main()
