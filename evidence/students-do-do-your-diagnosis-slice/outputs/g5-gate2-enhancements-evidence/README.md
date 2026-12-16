# Gate 2 follow-up A/B evidence

The updated `g5-gate2-checks-followup` branch is based on #521 at `d93bfb9`. The combined patch `../g5-gate2-followup-combined.patch` contains all four follow-up files and applies from that base. The incremental patch `../g5-gate2-enhancements.patch` adds the new variants after the checks-only patch.

| Switch | Effect |
| --- | --- |
| `--consolidate-step-checks` | Reads microbatch losses and pre-clip norm together before the optimizer update. Retains the TSAI post-update weight check. |
| `--sparse-experts` | Sorts valid top-k routes and executes batched expert projections. Preserves TSAI's idle-expert gradient behavior. Still reads capacity once per dispatch and pads to the busiest group. |
| `--global-attention sdpa` | Uses PyTorch SDPA for global attention and allows automatic backend selection. |
| `--global-attention flash` | Requires the FlashAttention SDPA backend for global attention. Local attention with sinks stays on the eager path. |
| `--trim-padding` | Crops each training microbatch to its longest live window. Preserves target and byte counts, sample order, and global loss normalization. |

New training metrics report scored tokens/sec, actual backbone positions, and peak GPU allocated GiB per training step. The run manifest records all switches.

## Local screening

RTX 3070 Laptop GPU, BF16, T2 Muon, context 512, global batch 8, microbatch 2, seed 1234, local fixtures. Six training steps per arm. Step medians and peak allocated memory cover steps 3–6. See `local-ab/comparison.json` and the per-arm manifests, logs, timing rows and exact commands under `local-ab/`.

| Variant | Median step | Before ÷ after | Peak allocated GiB |
| --- | ---: | ---: | ---: |
| TSAI path in #521 | 1.253 s | 1.00× | 7.15 |
| Consolidated checks | 0.828 s | 1.51× | 6.25 |
| Sparse MoE | 1.182 s | 1.06× | 7.03 |
| Global SDPA | 1.265 s | 0.99× | 7.12 |
| Padding trim | 1.321 s | 0.95× | 7.15 |
| All four | 1.073 s | 1.17× | 6.07 |

Checks and trim matched the baseline loss traces and final model hashes. Sparse, SDPA, and combined variants completed with different floating-point traces. The measured microbatches had no trailing positions that could be trimmed. SDPA selected the math backend and this local PyTorch build lacks FlashAttention. An earlier local sparse A/B also found a slowdown. These short screens support further measurement and give no gate result for production scale.

## Official Gate 2 comparison

Use `71bc0fb` with the [published TSAI Gate 2 diff](https://github.com/theschoolofai/era-v5-lab/pull/441) and then `../g5-gate2-enhancements-pinned-overlay.patch`. The local worktree `outputs/g5-gate2-pinned-variants` already contains these layers. Its default path preserves the pinned trainer's loss implementation. The runner uses the same source and shared inputs for each variant and changes only the candidate switches.

```text
python run_ab.py --trainer <pinned-worktree>/teams/05-architecture/harness/train_week2.py --output <fresh-output-root> --warmup 3 --attention flash -- <same Gate 2 trainer arguments, excluding --out and the variant switches>
```

Use the exact staged `runtime_fast.yaml`, resolution, tokenizer, table, train and holdout files, seed, optimizer, precision, and GPU. If doing a bounded comparison, pass the same `--stop-after` to all arms. Rerun with fresh outputs for repeatability. Report before and after median step times and their ratio, peak allocated memory, scored tokens/sec, and numerical results. If FlashAttention is unavailable, the runner records the failed variant. An explicit `--attention sdpa` run can measure the available backend separately.

The official staged runtime and input bundle were unavailable here. Review and publication remain pending #521 and the official A/B. The local branch updates have not been pushed.
