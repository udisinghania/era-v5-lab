# Paper-guided sparse MoE experiment — 20 November 2026

## Why this approach

The preceding bucketed implementation lost end to end. ScatterMoE and SonicMoE motivate examining expert backward and activation IO explicitly. The November Olmo-core report highlights device-side scheduling and shape-dependent crossovers. Read [the dated primary-source review](RESEARCH_REVIEW.md) for applicability and exclusions.

This experiment implements an explicit sparse expert backward in ordinary PyTorch. It restores each token's route gradients in a fixed order and recomputes the SwiGLU hidden value for weight gradients. It is not a reproduction of a paper's fused kernel. It still reads the maximum expert count to the CPU once per call, pads experts to that maximum, stacks weights and allocates temporary buffers. No token assignment is dropped or added.

Three paths separate the hypotheses: final #536 dense reference, ordinary maximum-load-padded sparse autograd, and the same sparse layout with explicit backward. A gain over the sparse control does not imply a gain over dense.

## Performance result

| Execution | Median step ms | Dense / candidate | Scored tokens/sec | Peak allocated GPU GiB |
| --- | ---: | ---: | ---: | ---: |
| dense | 857.48 | 1.000x | 3764.92 | 6.247 |
| padded_autograd | 1006.64 | 0.852x | 3214.48 | 6.251 |
| explicit_backward | 890.01 | 0.963x | 3627.04 | 5.879 |

The explicit backward reduced step time by **11.59%** versus ordinary padded sparse autograd. It used **5.90% less peak allocated memory** than dense, but took **3.79% more time per step**. Keep #536 for the current speed objective. Memory reduction is a separate measured benefit, not evidence of an overall speed win.

Each path ran in three fresh processes with rotated order, seed 1234, 20 steps and the first five excluded from steady-state timing. Hardware: RTX 3070 Laptop 8 GiB, torch 2.5.1/CUDA 12.1, BF16 compute, FP32 router and CE. No GPU clock lock; precise ratios are local estimates, not forecasts for TSAI's runner.

T2 geometry remains width 512, eight layers, 16 routed experts, top-2, one shared expert, FFN 768, GQA/RoPE/SwiGLU and vocabulary 131,072. Instantiated parameters: 237,052,416. Context is **512**, global batch 8, microbatch 2. The data are the same fixed pilot subset as the preceding experiment (128 train/eight validation documents), using tokenizer v0 and its matching P32 table. This is not official T2 context-2,048 or quality evidence.

Scored tokens/sec is non-ignored targets divided by summed post-warmup training-step seconds, excluding padding from the numerator. The table uses the median of the three run throughputs. Peak memory is the maximum post-warmup per-step `torch.cuda.max_memory_allocated` across repeats, divided by 2^30. The peak counter resets before each training step and includes resident model/optimizer/gradient allocations. Evaluation is excluded. This is neither reserved memory nor post-update allocation. Raw samples and exact commands are in `t2-context512/`.

The reference harness was copied locally. Its only trainer changes reset/read CUDA peak counters; model and optimizer source files remain byte-for-byte copies. The dense loss trace and final hash match the preceding uninstrumented #536 experiment, proving this instrumentation did not change that run's training result. The original reference worktree and user's checkout were not edited.

## Independent numerical assessment

- An independent double-precision finite-difference gradcheck passes for the custom expert backward with fixed routes.
- CPU primitive output/input-gradient/parameter-gradient relative L2 checks pass at 1e-5; BF16 checks pass at 1e-2. Cases include partial padding, all padding and collapsed routing. These are small-fixture checks, not a full-scale FP64 reference.
- Maximum BF16 relative L2 errors: output **0.0015966**, input gradient **0.0030905**, parameter gradient **0.0027278**.
- CPU/CUDA AdamW and Muon controls with identical supplied gradients produce identical parameters and optimizer states, including an idle expert with existing momentum. Real forward/backward trajectories differ; `optimizer_checks.json` records parameter, update and state drift over four small-model updates. Identical-gradient controls must not be read as identical real training updates.
- Every path repeats its own 20-step loss trace and final model hash bit-for-bit across three processes. Both sparse paths differ from dense. Explicit versus ordinary sparse backward has byte-identical loss traces: **True**, and identical final model hashes: **True** in this workload. This is observed agreement, not a proof for every shape or dtype.
- The real explicit trainer's step-10 checkpoint resumed through step 20 reproduces the uninterrupted loss trace, total-loss trace and final model hash exactly. Model, optimizer, RNG and sampler state are restored by the real trainer.
- Maximum full-trainer CE drift versus dense: **0.00205505 nats**. Final tiny-slice BPB difference: **0.00027008**. Do not interpret this slice as a quality comparison.
- All timed runs completed the trainer's finite-value checks. Formal production acceptance of trajectory drift remains a separate review decision.

## Reproduce

Use the existing torch-enabled Python from the workspace. Choose a fresh output directory for each performance run. Do not recreate the already-prepared reference destination.

```powershell
$py = 'C:/Users/udisi/Documents/Codex/2026-08-01/now/outputs/Assignment_6/.trainenv/Scripts/python.exe'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& $py outputs/g5-sparse-moe-research/paper-guided-2026-11-20/verify.py --harness outputs/g5-sparse-moe-research/paper-guided-2026-11-20/reference/harness --output outputs/g5-sparse-moe-research/paper-guided-2026-11-20/numerical_checks.json
& $py outputs/g5-sparse-moe-research/paper-guided-2026-11-20/verify_optimizer.py --harness outputs/g5-sparse-moe-research/paper-guided-2026-11-20/reference/harness --output outputs/g5-sparse-moe-research/paper-guided-2026-11-20/optimizer_checks.json
& $py outputs/g5-sparse-moe-research/paper-guided-2026-11-20/bench_ab.py --previous-experiment outputs/g5-sparse-moe-research/full-step/t2-context512 --output outputs/g5-sparse-moe-research/paper-guided-2026-11-20/t2-context512-repeat --repeats 3
& $py outputs/g5-sparse-moe-research/paper-guided-2026-11-20/check_resume.py --experiment outputs/g5-sparse-moe-research/paper-guided-2026-11-20/t2-context512-repeat
& $py outputs/g5-sparse-moe-research/paper-guided-2026-11-20/summarize.py --experiment outputs/g5-sparse-moe-research/paper-guided-2026-11-20/t2-context512-repeat
```

## What to test next

The explicit-backward control improves sparse execution, but the remaining host count read, packing and padded GEMMs remain. The next distinct candidate is device-offset grouped GEMM with GPU-side dispatch on a compatible environment. Another useful experiment is a workload-shape sweep to locate a crossover, with the same numerical gates. Neither is implemented or claimed faster here. No PR or compute request was opened.
