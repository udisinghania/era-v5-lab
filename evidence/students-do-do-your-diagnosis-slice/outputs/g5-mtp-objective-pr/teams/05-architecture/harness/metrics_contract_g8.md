# G5 loss clarification — proposed G8-compatible extension

This documents current smoke-harness behavior and proposed additive fields. It
is not a claim of G8 approval or external writer/alarm integration.

| Field | Meaning / unit |
|---|---|
| step | Zero-based training-step index |
| loss_ntp | Mean next-token cross-entropy, natural-log units; predicts t+1 |
| loss_mtp | Mean t+2 cross-entropy from a separate linear head, not a stacked MTP block |
| loss | Historical alias of loss_ntp; unchanged |
| loss_total | Actual pre-update objective: loss_ntp + mtp_weight * loss_mtp |
| mtp_weight | Resolved nonnegative finite loss.mtp_weight; default 1.0 preserves baseline |
| lr | AdamW learning rate |
| tokens_per_second | Existing input-token count / measured step wall time; not a new synchronized CUDA benchmark |
| gpu_alloc_gb | Existing allocator bytes / 1024**3, i.e. GiB despite historical name; 0 on CPU |

Each CE is averaged over its own valid target positions: T-1 for NTP, T-2 for
MTP in this unpadded fixture. Their weighted sum is an objective, not one combined
per-token CE. Do not compute token perplexity from loss_total.

Metrics are measured from the forward pass before the update and written once
per step. Existing buffering is unchanged; this PR does not promise ten-step
flush integration. Losses.txt remains the eight-decimal NTP trace. At weight 0
the MTP head is still constructed/evaluated/logged, but is excluded from the
backward objective; this is not a compute-saving architecture switch. Nonfinite
component or total losses abort before backward. Gradient/parameter alarm
coverage is outside this focused PR.
