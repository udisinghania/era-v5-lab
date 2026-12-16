# Executable capability boundaries

| Area | Executed master capability | Explicit boundary |
|---|---|---|
| Config handover | Literal inline source AST parsing, known key registry, declared WAITING sizes, strict concrete mode | WAITING is not a production runtime certificate |
| Model | FP32 GQA/MHA/MQA/MLA/hybrid/differential reference, independent QK/V geometry, mask/position controls, KE width adapter, optional tied/factorized head/MTP | Compact reference variants; no fused kernels, YaRN, FIM markers, reversible stack or certified paper reproduction |
| MoE | Dense fixed-order and unique-slot reference dispatch, shared/dense-prefix experts, batch/sequence aux, selection bias, padding/capacity, router diagnostics | No grouped GEMM or expert parallel dispatch; forward/backward equality checked at small shapes |
| Training | Single-process CPU/CUDA, same-environment seed/restart/XAI isolation, real-data input, WSD/mixture/token budget and monitor state | No merged DDP/TP/PP/ZeRO runtime; use original Revant backend or separate Kaggle bundle for those experiments |
| Data | Exact pinned ByteLevel bytes, disjoint document split, deterministic sampling, per-slice fixed evaluation | Token-budget trimming can omit a window tail on that visit; not strict full-epoch coverage |
| XAI | Detached/RNG-isolated native hooks, residual/attention/router/lens and Top-K probe | Random SAE probe is untrained; telemetry alone is not a collapse/interpretability proof |
| Metrics | Canonical and six agreed aliases, ratio-of-sums BPB vs macro BPB, exact CE traces, deterministic warning-state replay | Timings/memory are observations; native warnings require G8 calibration; component timers belong to G6 |
| External contracts | KE2 shape/provider hook and 4D/ZeRO-3 schema | Real G4 delivery, G7 runtime and G8 logger/alarms integration are pending |

Projected attention width is explicitly query_heads*qk_head_dim and output projection accepts query_heads*v_head_dim. This generalized geometry does not mathematically require hidden_size%query_heads==0. Standard equal-width GQA naturally satisfies that relation; checks enforce actual projection/GQA/rotary dimensions instead of rejecting valid decoupled projections.

MoE combine paths avoid scatter_add/index_add accumulation. The vendored Kronecker byte codec itself uses scatter_add under PyTorch's deterministic-algorithm guard; successful CUDA checks certify this tested environment, not an atomic-free claim about every dependency on every PyTorch build.

## Reversibility contract

The reversibility block now explicitly names the midpoint target, pending equations, replay/controller constraints, segment size and reconstruction/gradient tolerances. enabled=false is the executable default; tiny_moe.yaml explicitly selects method=none. Turning it on is rejected by executable validation and by Model construction. Activation checkpointing recomputes stored inputs; it is not an implemented inverse-reconstruction algorithm. No reversible memory saving or gradient correctness is claimed.
