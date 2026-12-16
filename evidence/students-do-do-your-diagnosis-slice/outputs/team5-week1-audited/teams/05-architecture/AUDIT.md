# Gap audit against the expanded Week 1 specification

Audited 26 Oct. Inputs are `outputs/team5-config-playground-v2/` (executable JSON experiment), `outputs/team5-session15-review/config_design_v4.json` (non-executable design), and the earlier `outputs/team5-config-v0-submission/` YAML candidate. Earlier experiment files and their recorded runs remain unchanged. This is a separate suite under `outputs/team5-week1-audited/teams/05-architecture/`.

PASS means directly present/tested; PARTIAL means useful pieces exist but the complete requirement is not met; FAIL means absent/incompatible. The new request extends the original instructor message with BPB, detailed explainability, and extra invariants; these were not all requirements of the earlier basic gate. Do not retroactively present them as previously implemented.

| Requirement | Prior status | Discrepancy / missing detail | New disposition |
|---|---|---|---|
| Required YAML file and team paths | PARTIAL | Playground is JSON; separate older YAML exists but does not contain the richer architecture | New suite uses exact requested relative paths; preserved experiments untouched |
| Default and source for every setting | PARTIAL | JSON has structured source metadata, not YAML comments; older YAML checker handles comments but not rich merged config | Ordinary YAML defaults plus inline source for every leaf; base source omissions cannot be hidden by override |
| Open production sizes plus runnable tiny values | PARTIAL | Design nulls intentionally fail; executable JSON is a toy rather than open production spec | Base nulls fail honestly; sourced tiny override resolves dimensions and passes 0 errors |
| G4 KE2 interface | PARTIAL | Reference KE v1 and design notes are not delivered KE2 adapter | Explicit status/layout/output width/adapter block, shape invariant, reference-only tiny status; actual KE2 still pending |
| Code/Indic vocabulary padding | PARTIAL | Brahmic fixed vocabulary present; padding rule and consistency not validated | Pinned Brahmic SHA/vocabulary/IDs; 128 alignment; padding masked from output loss |
| GQA, RoPE, SwiGLU and MoE | PASS | Prior runnable standard/latent architectures provide core building blocks; not all new invariants enforced | Tiny reference implements GQA, high-theta RoPE, QK norm, SwiGLU, E8 top2 shared1 |
| Architecture checker invariants | PARTIAL | JSON checker differs from official YAML checker; older YAML missing model/GQA/MoE/KE invariants | New checker validates geometry, even RoPE dimension, top-k, precision/eps, vocabulary, shapes, known schema and unsupported modes |
| Exact seed 1234 trace | PASS for historical runs only | Prior pairs have evidence for their old source/configs; they cannot certify newly refactored code | Fresh independent processes required and recorded for this suite |
| Falling loss and no NaNs | PARTIAL | Historical short runs finite/falling; does not prove each step decreases on arbitrary data | Fixture/probe test; exact outcomes recorded, no universal monotonicity promise |
| Avoid atomic MoE dispatch | PARTIAL | Previous code uses index_add; deterministic mode can guard it, but backend-sensitive | Dense expert evaluation and comparison masks avoid index_add/scatter_add; deliberately slow correctness reference |
| FP32 router/CE and deterministic flags | PASS | Previously present; new code must preserve before CUDA initialization | Enforced before importing torch; all reference computation FP32; TF32 disabled |
| Exact CE and auxiliary balancing loss | PASS | Present before; clear names and normalization still needed | Explicit raw CE and layer-mean aux, valid-token denominator |
| Router z-loss vs output z-loss | FAIL executable / PARTIAL design | Design suggestions did not implement both losses | Separate calculated terms, coefficients and canonical names |
| Token perplexity | FAIL executable | Not emitted by prior runner | exp(CE), excludes auxiliary terms |
| BPB across Code/Indic | FAIL executable | No original-byte denominator or boundary convention | All raw document tokens scored with BOS-only context, exact UTF-8 bytes, roundtrip/no truncation guards |
| Residual norm and input/output cosine | FAIL executable | Design metric list not runtime telemetry | Toggleable layer metrics |
| Attention entropy per head | FAIL executable | Optimized attention did not return probabilities for diagnostics | Explicit causal math attention; per-head entropy |
| Expert entropy/load violation/drop ratio | PARTIAL | Counts existed; full canonical definitions not consistently emitted | Slot-count entropy, max load violation, dropless ratio with explicit semantics |
| Logit lens | FAIL executable | Not implemented | Toggleable intermediate block readout through final norm/head |
| Nonfinite activation/gradient alarms | PARTIAL | Finite loss/grad checks existed; named contract and activation triggers incomplete | Named immediate events, activation/loss/gradient/parameter checks and fail-fast |
| G8 exact contract and flush behavior | PARTIAL | Design proposal was not the actual runnable sink contract | Exact names, units, shapes, cadence, implemented vs planned alarms; JSONL sink flushes <=10 steps |
| Instructor Muon + AdamW allocation | PARTIAL | Mixed optimizer existed but embedding decayed with head | Reserved roles preserved; embeddings and norms/biases no decay; exact parameter coverage |
| Midpoint | FAIL executable | Additive reversible is mathematically different; later session equations do not make code implemented | Explicitly rejected; standard residual is named control, not a midpoint substitute |
| Experiment arms/metrics/bars/hours | PARTIAL | Earlier plans did not match all new telemetry and BPB requirements | New exact-name plan covers routing, data/BPB, RoPE, KE2, telemetry, optimizer, latent and G8 integration |
| G6 performance/correctness gates | PARTIAL | Historical timings/grad tests do not establish new 5% or FP64 gate | Clear handoff reference; G6 still owns independent FP64 and timing validation |
| Production sizes and approval | FAIL / externally pending | Neither model configs nor historical cohorts determine official sizes or TSAI approval | Must receive actual sizes/KE2, validate no override, obtain approval by 31 Oct |

## Deliverability boundary

This is a verified **Week 1 tiny correctness reference**, not a production distributed training stack. No checkpoint/restart, Slurm, DeepSpeed, EP, low precision, midpoint or G4 KE2 implementation is claimed. DDP invocation is rejected until independently integrated. These are not required to produce the specified tiny single-process gate. Do not deploy experimental defaults as final model decisions.

No software can certify future G4/G8 deliveries or TSAI approval today. `config_v0.yaml` alone MUST report open fields until supplied; its nulls are not exceptions. For Tuesday, distribute base plus tiny overlay and the explicit pending-contract note. For Saturday, actual injected production configuration must pass without the tiny overlay, and the tiny repeatability pair must be rerun after any source change.
