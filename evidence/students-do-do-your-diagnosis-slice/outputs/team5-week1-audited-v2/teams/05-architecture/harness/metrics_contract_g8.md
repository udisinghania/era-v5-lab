# G8 metric and native XAI contract v2

Source: current user Week 1 refinement (26 Oct), current instructor G5/G6/G8 handoffs and Session 15 V5 monitoring decisions. The architecture and schema impose no domain names. Dataset/domain labels may be supplied by the data team without becoming architectural requirements.

## Payload and semantics

One JSON dictionary per update in `metrics.jsonl`; step starts at 1. Loss terms describe the pre-update training batch. Evaluation is post-update, on a fixed set of up to 64 held-out windows at the configured maximum sequence length and final curriculum theta. That fixed context/theta avoids changing the evaluation problem as the curriculum advances. Tiny configuration evaluates every step; larger runs use `training.eval_every`, and evaluation fields are absent between evaluations (never stale values masquerading as fresh measurements). Writes occur each step, flush at most every 10 steps, and on close; numerical alarms flush immediately.

Layer diagnostics live in `record['layers'][layer_index]`. Use `layer` and `head` labels, and `tap_point` for SAE records. Diagnostics run on step 1 and every `explainability.tap_every_steps`; logit lens runs on step 1 and its separate `explainability.logit_lens_every_steps` cadence. Missing/disabled diagnostics mean unavailable, not zero. Legacy `train/*`, `validation/*`, and original per-layer names are retained as aliases for old consumers; do not count aliases twice.

## Canonical global metrics

| Name | Exact meaning |
|---|---|
| `loss/total` | CE + current curriculum aux coefficient * raw aux + configured router-z coefficient * raw router-z + output-z coefficient * raw output-z |
| `loss/ce` | Exact full-vocabulary FP32-logit cross-entropy, NLL / valid target tokens |
| `loss/moe_aux` | Mean over layers of E * sum(f_e * mean(p_e)); f_e=assigned routed slots_e/(K*N) |
| `loss/router_z` | Mean over layers/valid tokens of logsumexp(router_logits)^2; unweighted term |
| `loss/logit_z` | Mean_valid logsumexp(vocabulary_logits)^2; unweighted, distinct from router z-loss |
| `train/perplexity` | exp(loss/ce); no regularizers |
| `train/bpb` | Training NLL/(ln(2)*exact scored token bytes) |
| `eval/ce` | Held-out aggregate NLL / held-out valid tokens |
| `eval/perplexity` | exp(eval/ce), computed from aggregate CE, NOT mean of batch perplexities |
| `eval/bpb` | Held-out aggregate NLL/(ln(2)*aggregate scored token bytes) |
| `probe/ce`, `probe/bpb` | Fixed training-window probe, post-update; wiring diagnostic |
| `train/valid_tokens`, `train/raw_utf8_bytes` | Actual training target count and exact scored text byte count |
| `curriculum/stage` | stage_1_warmup, stage_2_main, stage_3_anneal, or disabled |
| `curriculum/seq_len` | Active training context/chunk length |
| `curriculum/rope_theta` | Active training RoPE theta |
| `curriculum/moe_aux_loss_coeff` | Active auxiliary coefficient used in loss/total |
| `data/window_indices`, `data/batch_sha256` | Selected window indices and fingerprint of the actual padded targets; reproducibility checks |
| `stability/grad_norm_preclip`, `stability/clipped` | Global preclip norm across both optimizers; whether threshold exceeded |
| `optimizer/adamw_lr`, `optimizer/muon_lr` | Current optimizer rates; Muon rate zero if disabled |
| `perf/step_seconds`, `perf/tokens_per_second` | Synchronized local training-step time/rate; includes diagnostics, excludes evaluation and logging; NOT G6 component timings |

BPB: raw text is encoded once and its concatenated ByteLevel token bytes must exactly equal original UTF-8. Long documents are chunked without losing targets; each chunk receives its preceding token as context, or BOS for a document's first target. Denominator is the sum of exact bytes of the scored text tokens. Byte fragments may cross UTF-8 character boundaries between chunks; summing bytes is still exact. Pretokenized inputs require the pinned tokenizer fingerprint, reconstruct valid UTF-8 per document, and exclude structural BOS/EOS/PAD from targets. Their metric is BPB of reconstructed text; without raw source verification this does not prove identity to an external original dataset. Never use lossy individual-token decode lengths or include an EOS loss with zero corresponding text bytes. Compare BPB on identical text and boundary conventions. It is not comparable after arbitrary normalization/replacement of the underlying corpus.

## Layer and native probe metrics

| Exact name | Definition |
|---|---|
| `explain/residual_l2` | Mean valid-token block-output vector norm |
| `explain/residual_cosine` | Mean valid-token cos(block input, block output) |
| `explain/attention_entropy_per_head` | Mean valid-query -sum(p*ln p) for each causal attention head, in nats |
| `explain/expert_utilization_entropy` | Routed-slot entropy normalized by ln(E), using actual per-batch counts |
| `explain/max_load_violation` | max(count_e)/(K*N/E)-1 |
| `explain/dead_expert_count` | Number of experts with zero assignments in THIS batch; candidates, not proof of persistent dead experts |
| `explain/router_z` | Per-layer unweighted router z-loss |
| `moe/expert_counts` | Actual routed slot counts; sum=K*N, excludes shared expert |
| `moe/dropped_token_ratio` | 0 in this dropless reference; not a capacity stress-test result |
| `explain/logit_lens_ce` | Intermediate residual projected through final norm/head and scored on same targets |
| `explain/logit_lens_kl` | Mean_valid KL(final distribution || intermediate distribution), exact full-vocabulary FP32 logits; final block should be approximately zero |

SAE records: `layers[layer]['explain/sae']` is a list, each with `tap_point` and:

- `explain/sae_reconstruction_mse`: mean((reconstruction-activation)^2).
- `explain/sae_feature_l0`: mean number of nonzero selected positive features/token, <= configured top_k.
- `explain/sae_dead_feature_count`, `explain/sae_dead_feature_fraction`: features never active in the rolling tap-observation window.
- `explain/sae_observation_count`: number of tap observations currently in that window.

Probe modes: disabled by default; optional deterministic **random_topk_reference** is an untrained sparse projection, not an interpretable or calibrated SAE. `trained_topk` loads an explicit safe tensor checkpoint (encoder [D,F], decoder [F,D], optional bias [F]). A single checkpoint config supports one tap width; use native per-tap registration for different checkpoints. Neither TransformerLens nor SAELens is installed.

`model.hooks.register(callback)` receives `(point, layer, detached_copy)` at `resid_mid` (after attention residual), `mlp_out` (MoE output before residual addition, shared+routed), and `moe_router_logits` (FP32, before softmax). Padding is removed; shape is [valid_tokens, features]. Copies own storage so callbacks cannot mutate model activations. Snapshots are bounded to the latest forward. Custom probes register through `register_sae_probe(point, layer, callable)`; they return a numeric stats dictionary plus a Boolean active-feature vector. Neither hooks nor probes enter the optimization graph.

## Alarms and responsibility

Implemented fatal numerical alarms: `alarm/nonfinite_loss`, `alarm/nonfinite_activation`, `alarm/nonfinite_gradient`, `alarm/nonfinite_parameter`. Every-update checks run independent of explainability toggles. `alarms.jsonl` carries name and step, flushed immediately.

Implemented optional probe warning: `alarm/sae_dead_features`, with step/layer/point. Emit only once a full configured rolling observation window exists and inactive-feature fraction meets the threshold. Window counts **tap observations**, not training updates. Warning is not a scientific conclusion about model collapse; random-probe thresholds especially need calibration.

G8 future temporal detectors: `alarm/loss_spike`, `alarm/ema_drift`, `alarm/router_imbalance`, `alarm/dead_expert`, `alarm/throughput_drop`. These require separate calibrated history and G8's 3,000-value synthetic tests. Do not infer persistent expert death from one small batch. G6 owns independent FP64 correctness, MFU and component timers. G7 owns health, checkpoint and distributed infrastructure signals. ZeRO-3 and expert sharding fields are a contract only: the current train.py explicitly rejects nonzero stages rather than silently running stage 0.
