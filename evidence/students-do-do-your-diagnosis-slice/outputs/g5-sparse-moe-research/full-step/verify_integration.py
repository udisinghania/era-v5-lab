"""Matched full-model numerical, optimizer, deterministic and resume checks."""

import argparse
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from run_integrated import research_module


def relative(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-12))


def flat_parameters(model):
    return torch.cat([p.detach().flatten().float() for p in model.parameters()])


def optimizer_values(optimizer):
    floats, counters = [], []

    def collect(value, path=""):
        if isinstance(value, torch.Tensor):
            if value.is_floating_point():
                floats.append(value.detach().flatten().float().cpu())
            else:
                counters.append((path, value.tolist()))
        elif isinstance(value, dict):
            for key in sorted(value, key=str):
                collect(value[key], path + "/" + str(key))
        elif isinstance(value, (list, tuple)):
            for i, item in enumerate(value):
                collect(item, path + "/" + str(i))
        else:
            counters.append((path, value))

    collect(optimizer.state_dict())
    return torch.cat(floats), counters


def digest(model):
    out = hashlib.sha256()
    for name, value in model.state_dict().items():
        out.update(name.encode())
        out.update(value.detach().cpu().numpy().tobytes())
    return out.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harness", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.harness.resolve()))
    import week2.model as reference
    from week2.optim import build_optimizer
    from train_week2 import checked_step_losses, scored_ntp_loss

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    research, _ = research_module()
    candidate = research.candidate_type(reference.MoE)
    research.correctness(reference.MoE, candidate)

    spec = {
        "n_embd": 32, "n_head": 4, "n_kv_head": 2, "n_layer": 2,
        "norm_eps": 1e-5, "rope_theta": 10000.0, "mtp": False,
        "vocab_size": 256, "moe": {"ffn_hidden": 48, "num_experts": 4,
        "top_k": 2, "num_shared": 1, "bias": False},
    }
    rows = np.arange(256, dtype=np.uint8).reshape(-1, 1)
    lengths = np.ones(256, dtype=np.int16)
    original_moe = reference.MoE

    class Bucketed(candidate):
        def __init__(self, m):
            super().__init__(m, "sparse_bucketed")

    def make(path, device, initial):
        reference.MoE = original_moe if path == "dense" else Bucketed
        try:
            value = reference.LanguageModel(spec, rows, lengths).to(device)
        finally:
            reference.MoE = original_moe
        value.load_state_dict(initial)
        return value

    torch.manual_seed(1234)
    initial = deepcopy(reference.LanguageModel(spec, rows, lengths).state_dict())
    generator = torch.Generator().manual_seed(1234)
    batches = []
    for i in range(4):
        x = torch.randint(0, 256, (2, 16), generator=generator)
        y = torch.randint(0, 256, (2, 16), generator=generator)
        y[1, 8:] = -100
        batches.append((x, y))

    def update(model, optimizer, batch, bf16):
        x, y = (v.to(next(model.parameters()).device) for v in batch)
        optimizer.zero_grad(set_to_none=True)
        amp = torch.autocast("cuda", dtype=torch.bfloat16) if bf16 else nullcontext()
        with amp:
            ntp = scored_ntp_loss(model, x, y) / (y != -100).sum()
        ntp.backward()
        grads = torch.cat([p.grad.detach().flatten() for p in model.parameters()])
        assert torch.isfinite(grads).all()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        loss, _, _ = checked_step_losses([torch.stack((ntp.detach(), ntp.detach(), ntp.new_zeros(())))], norm)
        optimizer.step()
        assert torch.isfinite(flat_parameters(model)).all()
        return loss, grads

    report = {"cpu_primitive_padding_and_all_padding": "PASS", "comparisons": [], "repeat_and_resume": [], "identical_gradient_optimizer_controls": []}
    for device, bf16 in [("cpu", False), ("cuda", True)]:
        for kind in ("adamw", "muon"):
            settings = {"name": kind, "lr": 1e-3, "muon_lr": 1e-2, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0}
            left, right = (make(path, device, initial) for path in ("dense", "bucketed"))
            assert list(dict(left.named_parameters())) == list(dict(right.named_parameters()))
            opt_l, opt_r = (build_optimizer(m, settings) for m in (left, right))
            baseline = flat_parameters(left).clone()
            errors = []
            for step, batch in enumerate(batches, 1):
                loss_l, grad_l = update(left, opt_l, batch, bf16)
                loss_r, grad_r = update(right, opt_r, batch, bf16)
                pl, pr = flat_parameters(left), flat_parameters(right)
                sl, cl = optimizer_values(opt_l)
                sr, cr = optimizer_values(opt_r)
                assert cl == cr
                values = {
                    "step": step, "loss_abs": abs(loss_l - loss_r),
                    "gradient_relative_l2": relative(grad_r, grad_l),
                    "parameters_relative_l2": relative(pr, pl),
                    "update_relative_l2": relative(pr - baseline, pl - baseline),
                    "optimizer_state_relative_l2": relative(sr, sl),
                }
                errors.append(values)
            report["comparisons"].append({"device": device, "optimizer": kind, "errors": errors})

            # A genuine serialized checkpoint contains optimizer, model and RNG.
            # Batches here are fixed and indexed explicitly; trainer sampler
            # checkpoint/resume is exercised separately by the integration run.
            model = make("bucketed", device, initial)
            optimizer = build_optimizer(model, settings)
            uninterrupted = [update(model, optimizer, b, bf16)[0] for b in batches]
            expected_hash = digest(model)
            model = make("bucketed", device, initial)
            optimizer = build_optimizer(model, settings)
            repeated = [update(model, optimizer, b, bf16)[0] for b in batches]
            assert repeated == uninterrupted and digest(model) == expected_hash
            model = make("bucketed", device, initial)
            optimizer = build_optimizer(model, settings)
            resumed_trace = [update(model, optimizer, b, bf16)[0] for b in batches[:2]]
            buffer = io.BytesIO()
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "offset": 2,
                        "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()}, buffer)
            buffer.seek(0)
            saved = torch.load(buffer, map_location=device, weights_only=False)
            model = make("bucketed", device, initial)
            optimizer = build_optimizer(model, settings)
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            torch.set_rng_state(saved["rng"].cpu())
            torch.cuda.set_rng_state_all([s.cpu() for s in saved["cuda_rng"]])
            resumed_trace += [update(model, optimizer, b, bf16)[0] for b in batches[saved["offset"]:]]
            assert resumed_trace == uninterrupted and digest(model) == expected_hash
            report["repeat_and_resume"].append({"device": device, "optimizer": kind,
                "repeat_loss_and_model_bitwise": True, "serialized_resume_loss_and_model_bitwise": True})
            print(device, kind, "repeat/resume PASS; max numerical errors", {k: max(e[k] for e in errors) for k in errors[0] if k != "step"}, flush=True)

            # Separate changed gradients from changed optimizer semantics. Both
            # modules receive identical gradients, including zero tensors for an
            # expert that already has momentum from an earlier update.
            left, right = (make(path, device, initial) for path in ("dense", "bucketed"))
            opt_l, opt_r = (build_optimizer(m, settings) for m in (left, right))
            generator = torch.Generator().manual_seed(5678)
            for step in range(3):
                for (name, p), (_, q) in zip(left.named_parameters(), right.named_parameters()):
                    grad = torch.randn(p.shape, generator=generator).to(device)
                    if step > 0 and ".moe.experts.2." in name:
                        grad.zero_()
                    p.grad, q.grad = grad.clone(), grad.clone()
                opt_l.step()
                opt_r.step()
                assert torch.equal(flat_parameters(left), flat_parameters(right))
                sl, cl = optimizer_values(opt_l)
                sr, cr = optimizer_values(opt_r)
                assert torch.equal(sl, sr) and cl == cr
            report["identical_gradient_optimizer_controls"].append({"device": device, "optimizer": kind,
                "parameters_and_state_bitwise": True, "includes_zero_gradient_expert_with_existing_momentum": True})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf8")
    print("Verification completed", args.output, flush=True)


if __name__ == "__main__":
    main()
