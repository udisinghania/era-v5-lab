# G8 metric and alarm contract v0

Owner: G5; consumer: G8 logger/alarms due 29 Oct. This contract describes the actual single-process FP32 reference, not a promised distributed logger implementation. Source: current instructor handoff, Session 15 V5 monitoring decisions, and the user's expanded Week 1 specification (26 Oct).

## Record and timing conventions

`metrics.jsonl` contains one dictionary per optimizer update. Losses describe the **pre-update** model on that update's batch. Probe/validation losses describe the **post-update** model and appear at `training.eval_every` plus the final step. `step` starts at 1. All loss units are nats unless specified. Write each step; flush every 10 steps and on close. No elapsed time or hardware metadata belongs in `loss.txt`, the exact reproducibility trace.

Layer records are `record["layers"][layer_index]`. Send each to G8 with a `layer` label; per-head arrays have zero-based head indices. Do not combine layer/head dimensions into an unexplained global mean. Residual/attention telemetry is enabled on step 1 and every `telemetry.every_steps`; logit lens has its own toggle and cadence. Router summaries are currently emitted every update. Disabled/missing diagnostic means unavailable, never zero.

## Canonical names

| Exact name | Definition / units | Cadence |
|---|---|---|
| `step` | Completed optimizer update index | 1 |
| `train/ce` | Exact full-vocabulary NLL / valid text target tokens | 1 |
| `train/total_loss` | CE + aux coefficient * aux + router-z coefficient * router-z + logit-z coefficient * logit-z | 1 |
| `train/moe_aux_loss` | Layer mean of E * sum(f_e * mean_router_probability_e); f_e = assigned slots_e/(K*N) | 1 |
| `train/router_z_loss` | Layer mean of mean_valid(logsumexp(router_logits)^2), BEFORE coefficient | 1 |
| `train/logit_z_loss` | mean_valid(logsumexp(vocabulary_logits)^2), BEFORE coefficient | 1 |
| `train/token_perplexity` | exp(train/ce), excludes regularizers | 1 |
| `train/bpb` | NLL / (ln(2) * original UTF-8 bytes); excludes regularizers | 1 |
| `train/valid_tokens` | Actual text target count; excludes PAD, no EOS targets | 1 |
| `train/raw_utf8_bytes` | UTF-8 byte count of complete scored documents | 1 |
| `stability/grad_norm_preclip` | Global gradient L2 norm BEFORE clipping, both optimizers together | 1 |
| `stability/clipped` | Boolean preclip norm > threshold | 1 |
| `optimizer/adamw_lr` | Current AdamW learning rate | 1 |
| `optimizer/muon_lr` | Current Muon rate; zero when disabled | 1 |
| `perf/step_seconds` | Synchronized local training step: batch transfer through update checks; excludes evaluation, initialization and file writing | 1 |
| `perf/tokens_per_second` | Valid targets / perf/step_seconds | 1 |
| `probe/ce`, `probe/bpb` | Fixed training-document probe, post-update | eval |
| `validation/ce`, `validation/bpb` | Separate fixed held-out documents, post-update | eval |
| `residual/l2_mean` | Mean valid-token L2 norm of block output | telemetry; layer |
| `residual/input_output_cosine` | Mean valid-token cosine(block input, block output) | telemetry; layer |
| `attention/entropy_per_head` | Mean valid-query causal attention entropy in nats per head | telemetry; layer/head |
| `moe/expert_counts` | Routed expert slot counts; sum = K * valid tokens; excludes shared expert | 1; layer/expert |
| `moe/utilization_entropy` | -sum(f_e ln f_e)/ln(E); zero for E=1 | 1; layer |
| `moe/max_load_violation` | max(count_e)/(K*N/E) - 1 | 1; layer |
| `moe/dropped_token_ratio` | 0 in this dropless reference; not a capacity stress result | 1; layer |
| `logit_lens/ce` | Intermediate block readout through final RMSNorm + same dense head; diagnostic, not a trained early-exit head | enabled cadence; layer |

BPB conditions: documents are isolated; each complete document's tokens are all scored, including its first token using BOS context. BOS is not a target; EOS/PAD are not byte-bearing targets. Encoding must round-trip exactly to the raw text. Reject context overflow rather than silently truncate. Never sum individual lossy token decodes or include EOS in a text-byte denominator. Compare BPB only on the **same raw held-out text and boundary convention**. The smoke fixture is not a multilingual capability benchmark.

## Alarm events

`alarms.jsonl`: `{"name": "alarm/nonfinite_gradient", "step": 7}`; flush immediately and terminate. Implemented names:

- `alarm/nonfinite_loss`: nonfinite total loss before backward.
- `alarm/nonfinite_activation`: nonfinite block/final residual activation.
- `alarm/nonfinite_gradient`: any nonfinite assigned parameter gradient before clipping.
- `alarm/nonfinite_parameter`: any nonfinite parameter after update.

The loss/gradient/activation checks operate every update independent of explainability toggles. A CUDA/IO/config exception is an execution failure, not fabricated as a numerical alarm. Strict JSON serialization also rejects nonfinite diagnostics.

G8 requested future alarms (not implemented by this harness): `alarm/loss_spike`, `alarm/ema_drift`, `alarm/router_imbalance`, `alarm/dead_expert`, `alarm/throughput_drop`. Proposed limits and history windows require G8 calibration, including their 3,000-value synthetic test. Do not apply a 1,000-step detector to a 30-step smoke test. A tiny expert receiving zero tokens once is not automatically dead. Do not label `moe/utilization_entropy` as router probability entropy; these measure different things.

## Integration and ownership

G5 owns formulas and labels. G8 can replace the local JSONL sink with its logger, preserving names and ten-step flush behavior. Re-run empty-diff checks after integration. G6 owns detailed forward/backward/optimizer/component timings and MFU definition; this reference's timings include diagnostic overhead and do NOT establish their 5% repeat gate. G7 owns checkpoint and health signals. Expert all-to-all is not present in this single-process reference. No private roster or email is included.
