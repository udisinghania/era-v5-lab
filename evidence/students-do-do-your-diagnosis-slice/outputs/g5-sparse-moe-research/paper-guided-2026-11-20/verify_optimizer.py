"""Full-model numerical drift and optimizer semantics for the explicit path."""

import argparse
from contextlib import nullcontext
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from explicit_experts import candidate_type


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harness", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # Reuse previously exercised state comparison helpers, not its model path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "full-step"))
    from verify_integration import relative, flat_parameters, optimizer_values, digest
    sys.path.insert(0, str(args.harness.resolve()))
    import week2.model as reference
    from week2.optim import build_optimizer
    from train_week2 import scored_ntp_loss, checked_step_losses
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    spec = {"n_embd": 32, "n_head": 4, "n_kv_head": 2, "n_layer": 2, "norm_eps": 1e-5,
            "rope_theta": 10000.0, "mtp": False, "vocab_size": 256,
            "moe": {"ffn_hidden": 48, "num_experts": 4, "top_k": 2, "num_shared": 1, "bias": False}}
    rows = np.arange(256, dtype=np.uint8).reshape(-1, 1)
    lengths = np.ones(256, dtype=np.int16)
    original = reference.MoE
    explicit = candidate_type(original)
    torch.manual_seed(1234)
    initial = deepcopy(reference.LanguageModel(spec, rows, lengths).state_dict())

    def make(path, device):
        reference.MoE = original if path == "dense" else explicit
        try:
            model = reference.LanguageModel(spec, rows, lengths).to(device)
        finally:
            reference.MoE = original
        model.load_state_dict(initial)
        return model

    generator = torch.Generator().manual_seed(1234)
    batches = []
    for _ in range(4):
        x, y = (torch.randint(0, 256, (2, 16), generator=generator) for _ in range(2))
        y[1, 8:] = -100
        batches.append((x, y))

    def step(model, optimizer, batch, device):
        x, y = (t.to(device) for t in batch)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext():
            loss = scored_ntp_loss(model, x, y) / (y != -100).sum()
        loss.backward()
        assert all(p.grad is not None for p in model.parameters())
        grad = torch.cat([p.grad.flatten() for p in model.parameters()])
        assert torch.isfinite(grad).all()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        value, _, _ = checked_step_losses([torch.stack((loss.detach(), loss.detach(), loss.new_zeros(())))], norm)
        optimizer.step()
        assert torch.isfinite(flat_parameters(model)).all()
        return value, grad

    report = {"comparisons": [], "controls": []}
    for device in ("cpu", "cuda"):
        for kind in ("adamw", "muon"):
            settings = {"name": kind, "lr": 1e-3, "muon_lr": 1e-2, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0}
            left, right = (make(path, device) for path in ("dense", "explicit"))
            opt_l, opt_r = (build_optimizer(m, settings) for m in (left, right))
            start = flat_parameters(left).clone()
            errors = []
            for batch in batches:
                loss_l, gl = step(left, opt_l, batch, device)
                loss_r, gr = step(right, opt_r, batch, device)
                pl, pr = flat_parameters(left), flat_parameters(right)
                sl, cl = optimizer_values(opt_l)
                sr, cr = optimizer_values(opt_r)
                assert cl == cr
                errors.append({"loss_abs": abs(loss_r - loss_l), "gradient_relative_l2": relative(gr, gl),
                    "parameters_relative_l2": relative(pr, pl), "update_relative_l2": relative(pr - start, pl - start),
                    "optimizer_state_relative_l2": relative(sr, sl)})
            report["comparisons"].append({"device": device, "optimizer": kind, "errors": errors})
            expected = digest(right)
            repeat = make("explicit", device)
            repeat_opt = build_optimizer(repeat, settings)
            trace = [step(repeat, repeat_opt, b, device)[0] for b in batches]
            assert digest(repeat) == expected
            resumed = make("explicit", device)
            resumed_opt = build_optimizer(resumed, settings)
            trace_part = [step(resumed, resumed_opt, b, device)[0] for b in batches[:2]]
            buffer = io.BytesIO()
            torch.save({"model": resumed.state_dict(), "optimizer": resumed_opt.state_dict(), "offset": 2}, buffer)
            buffer.seek(0)
            saved = torch.load(buffer, map_location=device, weights_only=False)
            resumed, resumed_opt = make("explicit", device), None
            resumed_opt = build_optimizer(resumed, settings)
            resumed.load_state_dict(saved["model"])
            resumed_opt.load_state_dict(saved["optimizer"])
            trace_part += [step(resumed, resumed_opt, b, device)[0] for b in batches[saved["offset"]:]]
            assert trace_part == trace and digest(resumed) == expected

            # Isolate optimizer implementation from floating-point gradient drift.
            left, right = (make(path, device) for path in ("dense", "explicit"))
            opt_l, opt_r = (build_optimizer(m, settings) for m in (left, right))
            generator = torch.Generator().manual_seed(5678)
            for update in range(3):
                for (name, p), (_, q) in zip(left.named_parameters(), right.named_parameters()):
                    grad = torch.randn(p.shape, generator=generator).to(device)
                    if update and ".moe.experts.2." in name:
                        grad.zero_()
                    p.grad, q.grad = grad.clone(), grad.clone()
                opt_l.step()
                opt_r.step()
                sl, cl = optimizer_values(opt_l)
                sr, cr = optimizer_values(opt_r)
                assert torch.equal(flat_parameters(left), flat_parameters(right)) and torch.equal(sl, sr) and cl == cr
            report["controls"].append({"device": device, "optimizer": kind, "same_gradient_parameters_and_state_bitwise": True,
                "candidate_repeat_model_bitwise": True, "serialized_model_optimizer_resume_trace_and_model_bitwise": True})
            print(device, kind, "controls PASS", {key: max(e[key] for e in errors) for key in errors[0]}, flush=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
