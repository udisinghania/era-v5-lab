# MoE execution research review — cutoff 20 November 2026

Targeted review of primary papers, relevant full-text sections and authors' code. This is not an exhaustive literature search. Publication dates were checked; inference-only results are not presented as training evidence. No published speedup is projected onto our GPU.

| Work and verified date | Relevant idea | Fit for our experiment |
| --- | --- | --- |
| [Supercharging Olmo-core](https://arxiv.org/abs/2611.18956), 13 Nov 2026; sections 8–9 and appendix A | GPU-resident counts/offsets, device-scheduled grouped GEMM, explicit buffer lifetimes; measured crossover depends on shape | Strong systems guidance. Do not assume grouped GEMM wins for our smaller workload. Its distributed transport and B300 results are not reproduced here. |
| [GC-MoE](https://arxiv.org/abs/2611.04222), 3 Nov 2026 | Partition GPU resources for dispatch/compute overlap | Primarily multi-GPU FP8/FP4 decode on Hopper/Blackwell. Excluded from this single-GPU BF16 training experiment. |
| [SonicMoE](https://arxiv.org/abs/2512.14080), 16 Dec 2025; revised 26 Mar 2026; algorithm and backward sections | Reduce cached activations and IO; deliberately design backward and expert-output aggregation | Motivates testing an explicit backward. Our PyTorch candidate is not SonicMoE and does not implement its fused GPU kernels. |
| [Megatron Core training report](https://arxiv.org/abs/2603.07685), 8 Mar 2026; revised 10 Mar | Grouped GEMM, fusion and sync-free execution must work together | Supports measuring complete training steps, rather than inferring trainer speed from a layer-only result. |
| [NVIDIA fused MoE training kernels](https://developer.nvidia.com/blog/boosting-moe-training-throughput-with-advanced-fusion-kernels/), 15 Jun 2026 | Fuse GLU forward/backward work with GEMM; keep dynamic group sizes on device | Backend candidate for suitable hardware. A Python concatenation or handwritten backward alone does not reproduce these fused kernels. |
| [ScatterMoE](https://arxiv.org/abs/2403.08245), 13 Mar 2024; sections 2.2–2.2.1 | Combine grouped/scattered linear transforms and explicitly implement their backward | Older but directly relevant foundational work. Motivates replacing a generic gather/scatter autograd graph with controlled route-gradient recovery. |

## Why this next experiment

The previous load-grouped prototype lost end to end. A warmed CPU profile showed 519 `nonzero` calls versus 12 in the dense reference, and 2,295 `bmm` calls versus 651. These are operator counts, not kernel durations or an exact attribution of the regression. The installed Windows profiler cannot collect CUDA kernel activity.

The next controlled comparison is:

1. Final #536 dense reference.
2. Maximum-load-padded sparse execution with standard PyTorch autograd (control).
3. The same sparse layout with an explicit expert backward and fixed-order route-gradient reduction.

Comparing 2 against 3 isolates the backward implementation more closely than comparing only against dense. The explicit path recomputes the SwiGLU hidden value for weight gradients rather than retaining an additional hidden tensor. Performance and numerical behaviour are assessed independently.

The candidate preserves top-k selection, probabilities, valid routes, parameter names/shapes and the existing optimizer. It retains the dynamic maximum-count readback and padded expert buffers. It is therefore a limited experiment, not a sync-free, fused, block-sparse or trillion-parameter implementation.

## Hardware and algorithm boundaries

- Local environment: RTX 3070 Laptop (Ampere), torch 2.5.1, CUDA 12.1; no Triton, grouped_gemm or Transformer Engine installed, and no installed native grouped-mm API detected.
- [SonicMoE's repository](https://github.com/Dao-AILab/sonic-moe) lists Hopper/Blackwell hardware and a substantially newer software stack. Installing its package would not make its kernels compatible with this Ampere GPU. No package upgrade or installation was performed.
- SonicMoE's token-rounding routing may add or discard expert assignments. It is deliberately excluded: changing which experts process tokens would require a separate architectural/quality ablation, not just an execution comparison.
- Preallocated capacity must never silently drop routes in our execution experiments.
- The newest communication-overlap papers do not establish a benefit for a single-process trainer with no expert-parallel communication.

## Measurement contract

Three process repeats per path, seed 1234, identical data and sampler, T2 width/depth/expert dimensions and 131,072 vocabulary, context 512, global batch 8, microbatch 2, Muon plus the existing AdamW groups. Twenty steps per run; steps 1–5 excluded from steady-state timing. Rotate execution order across repetitions.

- Median step time: median of per-run medians.
- Scored tokens/sec: sum of non-ignored targets divided by summed training-step seconds; padding is excluded from the numerator.
- Peak allocated GPU memory: reset CUDA peak counters before each step, then read `max_memory_allocated` after the entire training step. Report GiB, including resident parameters, gradients and optimizer state. Evaluation is excluded. Do not substitute post-step allocation or reserved-memory values.
- Performance: before/after ratio, throughput and peak allocation, with per-run samples retained.
- Numerics: independent double-precision fixed-route gradcheck; CPU/BF16 outputs and gradients; optimizer semantics; repeated traces; checkpoint/resume; cross-path loss/weight drift. Candidate acceptance is not inferred from reproducibility alone.

All runs are local integration/performance experiments, not official T2 quality results. #536 and the user's G5 checkout remain unchanged.
