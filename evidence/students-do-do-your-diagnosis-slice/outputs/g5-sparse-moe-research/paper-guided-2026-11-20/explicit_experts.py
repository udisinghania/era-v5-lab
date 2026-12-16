"""Research sparse experts with explicit, deterministic route-gradient recovery.

General inspiration: ScatterMoE (2403.08245), SonicMoE (2512.14080), and
Olmo-core (2611.18956). This is a pure-PyTorch experiment, not their kernels.
It retains one host-visible maximum-count read and global maximum-load padding.
"""

import torch
from torch.nn import functional as F


class ExplicitExperts(torch.autograd.Function):
    @staticmethod
    def forward(ctx, flat, gates, choices, active, wg, wu, wd):
        tokens, width = flat.shape
        experts, hidden, _ = wg.shape
        topk = choices.shape[1]
        route = choices.masked_fill(~active[:, None], experts).flatten()
        route, order = route.sort(stable=True)
        offsets = torch.searchsorted(route, torch.arange(experts + 1, device=flat.device))
        counts = offsets.diff()
        capacity = max(int(counts.max()), 1)
        row = torch.arange(capacity, device=flat.device)
        live = row < counts[:, None]
        positions = (offsets[:-1, None] + row).masked_fill(~live, 0)
        route_ids = order[positions]
        dtype = torch.get_autocast_dtype(flat.device.type) if torch.is_autocast_enabled(flat.device.type) else flat.dtype
        # Explicit casts make backward use the operands of the forward GEMMs.
        with torch.autocast(flat.device.type, enabled=False):
            packed = flat[route_ids // topk].masked_fill(~live[..., None], 0).to(dtype)
            weights = (wg.to(dtype), wu.to(dtype), wd.to(dtype))
            gate = torch.bmm(packed, weights[0].transpose(1, 2))
            up = torch.bmm(packed, weights[1].transpose(1, 2))
            hidden_value = F.silu(gate) * up
            output = torch.bmm(hidden_value, weights[2].transpose(1, 2))
        group = route.clamp_max(experts - 1)
        slots = torch.arange(order.numel(), device=flat.device) - offsets[group]
        slots = (group * capacity + slots).masked_fill(route == experts, 0)
        inverse = torch.empty_like(order).index_copy(0, order, slots)
        accumulation = torch.float64 if flat.dtype == torch.float64 else torch.float32
        selected = output.flatten(0, 1)[inverse].reshape(tokens, topk, width).to(accumulation)
        selected = selected.masked_fill(~active[:, None, None], 0)
        result = (selected * gates.to(accumulation).unsqueeze(-1)).sum(1).to(flat.dtype)
        ctx.save_for_backward(packed, gate, up, output, *weights, gates, route_ids, live, inverse, active)
        ctx.tokens, ctx.topk, ctx.width = tokens, topk, width
        ctx.input_dtypes = flat.dtype, gates.dtype, wg.dtype, wu.dtype, wd.dtype
        ctx.accumulation = accumulation
        return result

    @staticmethod
    def backward(ctx, grad_output):
        packed, gate, up, output, wg, wu, wd, gates, route_ids, live, inverse, active = ctx.saved_tensors
        tokens, topk, width = ctx.tokens, ctx.topk, ctx.width
        acc = ctx.accumulation
        with torch.autocast(grad_output.device.type, enabled=False):
            # Pack dY directly by unique route id. No generic indexing autograd
            # graph is built: input gradients are recovered by inverse + sum.
            route_grad = grad_output.to(acc)[route_ids // topk]
            probabilities = gates.flatten()[route_ids].to(acc)
            dy = (route_grad * probabilities[..., None]).masked_fill(~live[..., None], 0).to(packed.dtype)
            dh = torch.bmm(dy, wd)
            hidden_value = F.silu(gate) * up  # recompute instead of retaining another hidden tensor
            dwd = torch.bmm(dy.transpose(1, 2), hidden_value)
            dup = dh * F.silu(gate)
            dsilu = dh * up
            sigmoid = gate.to(acc).sigmoid()
            dgate = (dsilu.to(acc) * sigmoid * (1 + gate.to(acc) * (1 - sigmoid))).to(packed.dtype)
            dwg = torch.bmm(dgate.transpose(1, 2), packed)
            dwu = torch.bmm(dup.transpose(1, 2), packed)
            # The two autocast linear inputs share an FP32 parent. Cast each
            # branch gradient before addition, like the reference cast backward.
            dx = torch.bmm(dgate, wg).to(acc) + torch.bmm(dup, wu).to(acc)
            dx = dx.masked_fill(~live[..., None], 0)
            routes_dx = dx.flatten(0, 1)[inverse].reshape(tokens, topk, width)
            routes_dx = routes_dx.masked_fill(~active[:, None, None], 0)
            grad_flat = routes_dx.sum(1)
            selected_y = output.flatten(0, 1)[inverse].reshape(tokens, topk, width).to(acc)
            grad_gates = (grad_output.to(acc)[:, None, :] * selected_y).sum(-1)
            grad_gates = grad_gates.masked_fill(~active[:, None], 0)
        flat_dtype, gates_dtype, wg_dtype, wu_dtype, wd_dtype = ctx.input_dtypes
        return (grad_flat.to(flat_dtype), grad_gates.to(gates_dtype), None, None,
                dwg.to(wg_dtype), dwu.to(wu_dtype), dwd.to(wd_dtype))


def candidate_type(reference):
    class ExplicitBackwardMoE(reference):
        def forward(self, x, valid):
            if any(expert.gate.bias is not None for expert in self.experts):
                raise ValueError("Research candidate requires bias-free experts")
            shape = x.shape
            flat = x.reshape(-1, shape[-1])
            active = valid.reshape(-1)
            with torch.autocast(x.device.type, enabled=False):
                scores = F.linear(flat.float(), self.router.weight.float()).softmax(-1)
            gates, choices = scores.topk(self.topk, dim=-1)
            gates = gates / gates.sum(-1, keepdim=True)
            wg = torch.stack([expert.gate.weight for expert in self.experts])
            wu = torch.stack([expert.up.weight for expert in self.experts])
            wd = torch.stack([expert.down.weight for expert in self.experts])
            output = ExplicitExperts.apply(flat, gates, choices, active, wg, wu, wd)
            for shared in self.shared:
                output = output + shared(flat) * active[:, None]
            return output.reshape(shape)

    return ExplicitBackwardMoE
