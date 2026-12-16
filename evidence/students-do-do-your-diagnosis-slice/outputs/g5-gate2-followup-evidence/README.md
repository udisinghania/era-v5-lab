# G5 Gate 2 checks follow-up draft

The local branch `g5/gate2-checks-followup` is in `outputs/g5-gate2-checks-followup`. It is based on #521 head `d93bfb9`. Commit `36ec673` adds an opt-in `--consolidate-step-checks` path and two tests. A patch containing just that commit is `../g5-gate2-checks-followup.patch`.

The candidate reads the microbatch losses and pre-clip gradient norm together and rejects nonfinite values before the optimizer update. It preserves the Gate 2 post-update parameter check. It replaces the extra gradient scan on the opt-in path, and can complete backward before reporting a nonfinite loss. The flag state is recorded in the run manifest.

## Local screening on #521

RTX 3070 Laptop GPU, BF16, T2 Muon, context 512, batch 8, microbatch 2, seed 1234, ten steps, local tokenizer-v0/P32 and text fixtures. Each comparison uses the same batches and scores 28,236 training targets in steps 4–10. Median step timings for steps 4–10 follow.

| Path | Per-run median seconds per step |
| --- | --- |
| TSAI dense | 1.313, 1.279, 1.610 |
| Consolidated checks, TSAI dense | 0.916, 0.870 |
| Sparse dispatch, original checks | 1.764, 1.685 |

The ratio of the dense median across runs to the consolidated-checks median is **1.47×**. All five dense runs produced byte-identical loss traces and the same final model hash with checks either on or off. Sparse dispatch was slower in both local comparisons and remains in the research checkout `outputs/g5-gate2-followup`. The earlier SDPA and padding-trim experiments are outside this two-file PR candidate.

The checks-only branch passed **133 G5 tests**.

## Official Gate 2 A/B gate

The harness-only overlay `../g5-gate2-checks-pinned-ab-overlay.patch` applies to `71bc0fb` with the published TSAI Gate 2 diff applied first. It preserves that pin's loss calculation. The A/B worktree at `outputs/g5-gate2-pinned-checks` already contains both changes.

A second local screen using that pinned source used the same local fixtures and context 512, batch 8, microbatch 2. One eight-step run per arm gave medians of **2.383 s before** and **0.873 s after** across steps 4–8, or **2.73×**. Both runs scored 20,153 targets in the measured window and matched byte for byte on the training loss trace, final model hash, and held-out BPB.

Use TSAI's staged Gate 2 `runtime_fast.yaml`, resolution, arm, tokenizer, table, train and holdout files, provenance, seed, and GPU. Run the same Gate 2 command twice with fresh output paths. Add `--consolidate-step-checks` in the second run. For short timing, use the same `--stop-after` in both and compare the same post-warmup step numbers. Record source and input hashes, both median `perf/step_ms` values, `before_ms / after_ms`, and whether the losses and final model hash match. Publish the follow-up after #521 merges and a matched official run shows a gain.

The staging inputs were unavailable in this checkout. The local fixture results are a screening benchmark.
