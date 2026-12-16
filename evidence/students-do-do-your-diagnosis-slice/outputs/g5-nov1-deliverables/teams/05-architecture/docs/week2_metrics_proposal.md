# Week-2 metrics proposal — coordinate with G8

No canonical G8 approval is claimed. Preserve existing Week-1 aliases through an
adapter if retained; do not silently change loss or memory-unit meanings.

| Proposed metric | Definition |
|---|---|
| train/ce_loss | Mean scored next-token CE in natural-log units |
| loss/total | Actual optimized objective, with explicit auxiliary weights |
| val/nll_nats | Sum of scored heldout next-token negative log probabilities |
| val/utf8_bytes | Exact raw-byte denominator corresponding to the scored text |
| val/bpb | val/nll_nats / ln(2) / val/utf8_bytes |
| perf/step_ms | Full optimizer update including all microsteps; G6 defines synchronization/timing scope |
| memory/peak_allocated_bytes | Peak allocated device bytes with agreed reset scope |
| parameters/total | Actual total model parameters; count tied tensors once |
| moe/expert_load | Per-layer counts under a specified assignment/token counting policy |
| stability/nonfinite_count | Count of nonfinite observations under explicit loss/gradient/parameter checks |
| attention/kv_cache_bytes_per_token | Optional estimate or measured value, explicitly labelled and scoped |

Report sums and denominator alongside BPB. Exclude auxiliary/MTP/router losses.
A zero-byte denominator is an error, not BPB=0. Reduce NLL sums and byte counts
across workers before division. Keep special-token, ignored-target and document
boundary policies fixed. Token count is not a substitute for raw UTF-8 bytes.

The selected seeds share data ordering for paired arm comparisons; record model
seed and loader seed independently. Validation runs under eval/no_grad and must
not mutate router-bias controllers or training RNG/sampler state. These are future
harness acceptance checks, not claims this planning pack implements an evaluator.
