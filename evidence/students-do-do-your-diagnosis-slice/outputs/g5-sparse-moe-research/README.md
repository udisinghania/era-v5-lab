# Sparse MoE research: load-grouped expert batches

**Follow-up result:** the integrated trainer test was slower with this candidate: 854.66 ms versus 1,335.22 ms per step (56.23% more time). Keep the final #536 dense path. See [the full-trainer report](full-step/REPORT.md) for matched timings, numerical/optimizer checks and exact checkpoint-resume evidence. The layer-only gains below did not carry through to that workload.

This is a standalone experiment. It does not modify the G5 checkout or PR #536.
The purpose is to test alternatives to padding every expert to the busiest expert's token count.

## What was measured

- GPU: NVIDIA GeForce RTX 3070 Laptop GPU; PyTorch 2.5.1, CUDA 12.1.
- T2 expert geometry: width 512, expert hidden width 768, 16 routed experts, top-2, one shared expert, bias disabled.
- 4,096 tokens per MoE layer, corresponding to microbatch 2 at context 2,048.
- BF16 autocast with FP32 routing, seed 1234, deterministic algorithms enabled.
- Synthetic activations; balanced random routing, 25% padding, and deliberately collapsed routing.
- Each number is the median of two repetition medians, with five warmups and 20 measured forward/backward iterations per repetition. Implementation order is reversed in the second repetition.
- Packing, weight stacking, CPU readbacks and backward are included. Optimizer updates and the rest of the transformer are excluded.

The reference is the unmodified TSAI dense MoE from the checks-only suite:
`../g5-536-checks-only/teams/05-architecture/harness/week2/model.py`.
Reference SHA-256: `4ed5f77137a135b72f5f9b0403fefc8c1d367b08ea6e325f002756ab6dfe9b06`.

## Results

Lower time is better. Ratios mean dense-reference time divided by candidate time.

| Implementation | Balanced routing, ms | 25% padding, ms | Collapsed routing, ms |
| --- | ---: | ---: | ---: |
| TSAI dense reference | 30.84 | 30.88 | 31.06 |
| Sparse, all experts padded to largest load | 11.88 | 12.05 | 72.22 |
| Same sparse packing, combined gate/up projection | 11.98 | 12.10 | 71.29 |
| Sparse, experts grouped by rounded load | 16.57 | 16.19 | 11.88 |

The load-grouped prototype measured 1.86x, 1.91x and 2.61x the reference speed in these three cases. The old padded implementation was faster when loads were balanced. Combining gate/up projections did not provide a useful improvement in this test.

Under collapsed routing, all tokens choose the same two experts. There are 8,192 useful routes. Largest-load padding allocates 65,536 slots, whereas load grouping allocates 8,192. This isolates one reason that a sparse implementation can lose to dense computation.

These are NOT official T2 trainer ratios, real-data routing measurements, or evidence that the prior official #536 sparse result is wrong. Full training can have different bottlenecks, routing distributions and hardware behavior.

## Correctness evidence

The benchmark asserts CPU FP32 output, input-gradient and parameter-gradient agreement, including padded and entirely padded inputs. It also compares BF16 outputs and both types of gradients at the timed geometry. Maximum observed BF16 relative L2 error across the three cases and candidates was approximately 0.003152. The script's exploratory BF16 guard is 0.03; this is not a replacement for G6's independent precision acceptance tests.

No token routes are dropped. Parameter names and shapes match the reference; inactive expert gradients remain tensors to match the dense reference's optimizer semantics. This experiment does not verify complete optimizer trajectories, checkpoint/resume equivalence, or bit-identical reference losses.

## How the new candidate works

1. Sort valid top-2 routes by expert.
2. Round each non-empty expert load up to a multiple of 64.
3. Batch experts with the same rounded load, instead of padding all experts to the global maximum.
4. Compute SwiGLU projections with batched matrix multiplication.
5. Restore route order and combine the original router weights.

This is a pure-PyTorch research fallback, not a production kernel. It still reads counts back to the CPU, loops over experts to form bins, loops over bins, stacks expert weights each forward, and performs dynamic-size selections. Those costs are timed, but they conflict with the lab's desired GPU-only hot path. Do not submit this fallback as an optimized TSAI job implementation.

The next candidate should use a GPU grouped/ragged GEMM and device-side permutation with the actual token count for each expert. NVIDIA's Megatron Core documents grouped expert GEMMs and permutation fusion: https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/moe.html . That backend was not benchmarked here. The installed Windows/PyTorch environment has no grouped-GEMM extension or Triton available.

## Reproduce

Run from the diagnosis-slice workspace. Choose a new output directory for each run.

```powershell
$py = 'C:/Users/udisi/Documents/Codex/2026-08-01/now/outputs/Assignment_6/.trainenv/Scripts/python.exe'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& $py outputs/g5-sparse-moe-research/bench_sparse_moe.py --reference-model outputs/g5-536-checks-only/teams/05-architecture/harness/week2/model.py --output outputs/g5-sparse-moe-research/t2-layer-4096-repeat --tokens 4096 --width 512 --hidden 768 --experts 16 --warmup 5 --iterations 20
```

Raw timings, route counts, numerical errors, hashes and environment are in `t2-layer-4096/results.json`.

Before considering a PR: measure real per-layer load distributions; test GPU grouped GEMM on the target platform; verify G6 forward/backward tolerances, optimizer behavior, determinism and resume; then run matched end-to-end A/B timings against the merged Gate 2 baseline.
