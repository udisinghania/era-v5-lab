# Tiny MoE training review — 25 October 2026

**PASS: both 500-step single-GPU runs completed and have byte-identical training AND validation loss traces.** Comparison checked matching configuration, dataset/tokenizer/source fingerprints, batch and recorded environment. Current package source files match the run manifest: True.

| Measurement | Run A | Run B |
|---|---:|---:|
| Total parameters | 18,744,960 | 18,744,960 |
| Completed steps | 500 | 500 |
| Initial training NTP loss | 11.815128 | 11.815128 |
| Final training NTP loss | 8.278217 | 8.278217 |
| Mean training loss, first 50 steps | 11.673049 | 11.673049 |
| Mean training loss, last 50 steps | 8.840373 | 8.840373 |
| Initial fixed-subset validation NTP loss | 11.820814 | 11.820814 |
| Final fixed-subset validation NTP loss | 9.022155 | 9.022155 |
| Valid training targets processed | 320,598 | 320,598 |
| Aggregate valid targets/second | 2509.9 | 2475.6 |
| Sum of training-step durations, seconds | 127.73 | 129.50 |
| Peak PyTorch allocated memory, GiB | 0.541 | 0.541 |

Hardware: RTX 3070 Laptop GPU, one GPU, FP32. No new training was launched during this review. Logged losses and throughput are finite. Both traces have continuous steps 1–500. Per-layer route counts equal valid token counts at every step.

## Expert utilization

Aggregate across all steps; both runs match:
- Layer 1: [25.63, 24.44, 24.45, 25.49] percent across experts 0–3.
- Layer 2: [26.0, 23.65, 24.66, 25.69] percent across experts 0–3.

This does not suggest aggregate expert starvation. Individual steps are less balanced; aggregate balance alone does not establish expert specialization or routing quality.

## Interpretation and limits

The observed setup satisfies the same-seed, same-environment loss-repeatability check. Training and held-out subset loss both decreased. Validation is only 32 fixed windows / 3,908 valid targets, not the full 2.69M-token validation pool, and does not establish all-language/domain performance. Training consumed only 320,598 valid targets per run, not the entire 31.66M-token pool. Training start/end losses are on different batches; the 50-step averages also decline and support the trend.

Timing is expected to differ: aggregate throughput differs by about 1.37% relative to A. These are harness measurements, not Team 6's standardized performance baseline or target-node results. Training-step durations exclude startup and validation; peak allocated memory excludes other CUDA/process memory.

Still pending: CPU repeated-training, cross-device comparisons, 2/4-GPU DDP, DeepSpeed ZeRO-3, the 100M model run, stratified/full validation, checkpoint restore and Team 8 monitoring integration. These runs do not substantiate the colleague's different hardware/framework results.
