"""Explore sparse expert projections against the unmodified G5 dense reference."""

import argparse
from copy import deepcopy
import importlib.util
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch.nn import functional as F


def candidate_type(reference):
    class ResearchMoE(reference):
        def __init__(self, spec, implementation):
            super().__init__(spec)
            self.implementation = implementation

        def forward(self, x, valid):
            if self.implementation == "dense":
                return super().forward(x, valid)
            shape = x.shape
            flat = x.reshape(-1, shape[-1])
            active = valid.flatten()
            with torch.autocast(x.device.type, enabled=False):
                scores = F.linear(flat.float(), self.router.weight.float()).softmax(-1)
            gates, choice = scores.topk(self.topk, dim=-1)
            gates = gates / gates.sum(-1, keepdim=True)
            experts = len(self.experts)
            route = choice.masked_fill(~active[:, None], experts).flatten()
            route, order = route.sort(stable=True)
            offsets = torch.searchsorted(route, torch.arange(experts + 1, device=x.device))
            counts = offsets.diff()
            if self.implementation == "sparse_bucketed":
                result = self.bucketed(flat, active, gates, route, order, offsets, counts)
                for shared in self.shared:
                    result = result + shared(flat) * active[:, None]
                return result.reshape(shape)
            capacity = max(int(counts.max()), 1)
            row = torch.arange(capacity, device=x.device)
            live = row < counts[:, None]
            positions = (offsets[:-1, None] + row).masked_fill(~live, 0)
            packed = flat[order[positions] // self.topk].masked_fill(~live[..., None], 0)

            # Keep the original parameter names and optimizer grouping. Packing
            # weights each forward still costs bandwidth and is included in timing.
            wg = torch.stack([expert.gate.weight for expert in self.experts])
            wu = torch.stack([expert.up.weight for expert in self.experts])
            if self.implementation == "sparse_fused_up":
                gate, up = torch.bmm(packed, torch.cat((wg, wu), dim=1).transpose(1, 2)).chunk(2, dim=-1)
            else:
                gate = torch.bmm(packed, wg.transpose(1, 2))
                up = torch.bmm(packed, wu.transpose(1, 2))
            down = torch.stack([expert.down.weight for expert in self.experts])
            output = torch.bmm(F.silu(gate) * up, down.transpose(1, 2))

            group = route.clamp_max(experts - 1)
            positions = torch.arange(order.numel(), device=x.device) - offsets[group]
            positions = (group * capacity + positions).masked_fill(route == experts, 0)
            inverse = torch.empty_like(order).index_copy(0, order, positions)
            selected = output.flatten(0, 1)[inverse].reshape(flat.shape[0], self.topk, -1)
            selected = selected.float().masked_fill(~active[:, None, None], 0)
            result = (selected * gates.unsqueeze(-1)).sum(1).to(flat.dtype)
            for shared in self.shared:
                result = result + shared(flat) * active[:, None]
            return result.reshape(shape)

        def bucketed(self, flat, active, gates, route, order, offsets, counts):
            """Research fallback: one count readback and a GEMM group per load bin."""
            groups = {}
            for expert, count in enumerate(counts.cpu().tolist()):
                if count:
                    capacity = ((count + 63) // 64) * 64
                    groups.setdefault(capacity, []).append(expert)
            wg = torch.stack([expert.gate.weight for expert in self.experts])
            wu = torch.stack([expert.up.weight for expert in self.experts])
            wd = torch.stack([expert.down.weight for expert in self.experts])
            sorted_output = flat.new_zeros((order.numel(), flat.shape[-1]))
            for capacity, experts in groups.items():
                indices = torch.tensor(experts, device=flat.device)
                row = torch.arange(capacity, device=flat.device)
                live = row < counts[indices, None]
                positions = offsets[indices, None] + row
                # Valid positions are disjoint across expert groups.
                safe = positions.masked_fill(~live, 0)
                packed = flat[order[safe] // self.topk].masked_fill(~live[..., None], 0)
                gate = torch.bmm(packed, wg[indices].transpose(1, 2))
                up = torch.bmm(packed, wu[indices].transpose(1, 2))
                output = torch.bmm(F.silu(gate) * up, wd[indices].transpose(1, 2))
                # Filtering performs a dynamic-size GPU selection in this pure
                # PyTorch fallback. This cost is included in measured timing.
                sorted_output = sorted_output.index_copy(0, positions[live], output[live].to(flat.dtype))
            if not groups:
                sorted_output = sorted_output + (wg.sum() + wu.sum() + wd.sum()) * 0
            inverse = torch.empty_like(order).index_copy(0, order, torch.arange(order.numel(), device=flat.device))
            selected = sorted_output[inverse].reshape(flat.size(0), self.topk, -1)
            selected = selected.float().masked_fill(~active[:, None, None], 0)
            return (selected * gates.unsqueeze(-1)).sum(1).to(flat.dtype)

    return ResearchMoE


def correctness(reference, candidate):
    spec = {"n_embd": 16, "moe": {"ffn_hidden": 24, "num_experts": 4, "top_k": 2, "num_shared": 1, "bias": False}}
    for all_padding in (False, True):
        torch.manual_seed(1234)
        base = reference(spec)
        x = torch.randn(2, 7, 16)
        valid = torch.ones(2, 7, dtype=torch.bool)
        valid[:, -2:] = False
        if all_padding:
            valid.zero_()
        target = torch.randn_like(x)
        for implementation in ("sparse_padded", "sparse_fused_up", "sparse_bucketed"):
            left = deepcopy(base)
            right = candidate(spec, implementation)
            right.load_state_dict(base.state_dict())
            a, b = (x.clone().requires_grad_() for _ in range(2))
            expected, actual = left(a, valid), right(b, valid)
            torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
            (expected * target).sum().backward()
            (actual * target).sum().backward()
            torch.testing.assert_close(b.grad, a.grad, rtol=3e-5, atol=3e-6)
            for p, q in zip(left.parameters(), right.parameters()):
                assert p.grad is not None and q.grad is not None
                torch.testing.assert_close(q.grad, p.grad, rtol=3e-5, atol=3e-6)


def routing_stats(model, x, valid):
    with torch.no_grad():
        scores = model.router(x.float())
        choice = scores.topk(model.topk, dim=-1).indices
        counts = torch.bincount(choice[valid].flatten(), minlength=len(model.experts)).cpu().tolist()
    live = sum(counts)
    padded = len(counts) * max(max(counts), 1)
    bucketed = sum(((count + 63) // 64) * 64 for count in counts)
    return {
        "expert_counts": counts,
        "live_routes": live,
        "padded_slots": padded,
        "sparse_padding_ratio": padded / max(live, 1),
        "bucketed_slots": bucketed,
        "bucketed_padding_ratio": bucketed / max(live, 1),
        "dense_token_expert_pairs": x.shape[0] * len(counts),
    }


def relative_error(actual, expected):
    return float((actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-12))


def bf16_parity(models, inputs, valid, target):
    errors = {}
    expected = None
    for name, model in models.items():
        model.zero_grad(set_to_none=True)
        x = inputs.detach().clone().requires_grad_()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(x, valid)
            loss = (output.float() * target).sum()
        loss.backward()
        gradient = torch.cat([p.grad.flatten() for p in model.parameters()])
        if name == "dense":
            expected = (output.detach().clone(), x.grad.detach().clone(), gradient.detach().clone())
        errors[name] = {
            "output_relative_l2": relative_error(output.detach(), expected[0]),
            "input_grad_relative_l2": relative_error(x.grad, expected[1]),
            "parameter_grad_relative_l2": relative_error(gradient, expected[2]),
        }
        if any(value > 0.03 for value in errors[name].values()):
            raise ValueError(f"BF16 reference comparison exceeded 0.03 for {name}: {errors[name]}")
        model.zero_grad(set_to_none=True)
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--hidden", type=int, default=768)
    parser.add_argument("--experts", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    args = parser.parse_args()
    module_spec = importlib.util.spec_from_file_location("g5_reference_moe", args.reference_model)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    candidate = candidate_type(module.MoE)
    torch.manual_seed(1234)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    correctness(module.MoE, candidate)
    print("CPU FP32 outputs, input gradients, parameter gradients and all-padding checks passed", flush=True)
    device = torch.device("cuda")
    spec = {"n_embd": args.width, "moe": {"ffn_hidden": args.hidden, "num_experts": args.experts, "top_k": 2, "num_shared": 1, "bias": False}}
    report = {
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
        "reference_model_sha256": hashlib.sha256(args.reference_model.read_bytes()).hexdigest(),
        "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "seed": 1234, "precision": "bf16 autocast, fp32 routing", "timing": "single-layer forward + backward",
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "cases": {},
    }
    args.output.mkdir(parents=True, exist_ok=False)
    for case in ("natural_full", "natural_25pct_padding", "collapsed_full"):
        torch.manual_seed(1234)
        base = module.MoE(spec).to(device)
        inputs = torch.randn(args.tokens, args.width, device=device)
        valid = torch.ones(args.tokens, dtype=torch.bool, device=device)
        if case == "natural_25pct_padding":
            valid[args.tokens * 3 // 4:] = False
        if case == "collapsed_full":
            with torch.no_grad():
                base.router.weight.zero_()
                base.router.weight[:, 0] = torch.arange(args.experts, device=device)
                inputs[:, 0] = 1
        target = torch.randn_like(inputs) / math.sqrt(inputs.numel())
        stats = routing_stats(base, inputs, valid)
        models = {}
        for name in ("dense", "sparse_padded", "sparse_fused_up", "sparse_bucketed"):
            model = candidate(spec, name).to(device)
            model.load_state_dict(base.state_dict())
            models[name] = model
        del base
        result = {"routes": stats, "bf16_parity": bf16_parity(models, inputs, valid, target), "implementations": {}}
        for repetition, order in enumerate((list(models), list(reversed(models)))):
            for name in order:
                for other in models.values():
                    other.zero_grad(set_to_none=True)
                model = models[name]
                x = inputs.detach().clone().requires_grad_()

                def step():
                    model.zero_grad(set_to_none=True)
                    x.grad = None
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        output = model(x, valid)
                        loss = (output.float() * target).sum()
                    loss.backward()

                for _ in range(args.warmup):
                    step()
                times = []
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                for _ in range(args.iterations):
                    started = time.perf_counter()
                    step()
                    torch.cuda.synchronize()
                    times.append(1000 * (time.perf_counter() - started))
                peak = torch.cuda.max_memory_allocated() / 1024**3
                assert math.isfinite(float(loss_for_health(model, x, valid)))
                record = {"repetition": repetition, "step_ms": times, "median_ms": statistics.median(times), "peak_allocated_gib": peak}
                result["implementations"].setdefault(name, []).append(record)
                print(case, name, repetition, round(record["median_ms"], 3), flush=True)
        baseline = statistics.median(row["median_ms"] for row in result["implementations"]["dense"])
        result["before_div_after"] = {
            name: baseline / statistics.median(row["median_ms"] for row in records)
            for name, records in result["implementations"].items()
        }
        report["cases"][case] = result
        (args.output / "results.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        del models, model, x, inputs, target
        torch.cuda.empty_cache()


@torch.no_grad()
def loss_for_health(model, x, valid):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(x, valid).float().mean()


if __name__ == "__main__":
    main()
