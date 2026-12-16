# Decisions to close before execution

These are proposed coordination questions, not new instructor requirements.

| Decision | Responsible counterpart | Needed by |
|---|---|---|
| Named lead, experiment owners, rotation members and G6 receiver | G5 lead | 1 Nov planning approval |
| Approve arms, numeric pass bars, paired seeds and compute caps | G5 lead/TSAI | 1 Nov plan; calibration before requests |
| Tokenizer v0 artifact/hash and special-token map | G3; G10 if format conflicts remain | 2 Nov harness |
| Real table artifact/hash, dtype, normalization and projection semantics | G4 | 2 Nov harness |
| Dense/SwiGLU width policy and specified-size parameter-accounting discrepancy | G5 lead/TSAI | Before correctness run |
| Fixed baseline: norm/eps, router objective, precision, MTP on/off, optimizer and schedule | G5 harness/experiment owners | Before LR sweep |
| Shared factory or validated G5-to-G6 adapter | G5 harness + G6 | Handover now; executable bridge before benchmarks |
| Holdout release, document boundaries, byte mapping and scored-byte policy | Data/evaluation owners | 2 Nov |
| Fingerprint scope/tool and actual zero-match report | G9 + data owner | 2 Nov |
| G8 names/formulas/cadence and external writer integration | G8 + harness owner | 2 Nov |
| Muon algorithm/version, group ownership, LR convention/calibration | EXP-2 + G6 | 4 Nov request |
| EXP-5 equations, tying, full-vocab likelihood and parameter accounting | EXP-5 + G4 | 4 Nov request |
| Fallback for v0 null/absent fields with no result | G5 lead/TSAI | 12 Nov proposal |

G4 inspected evidence says raw width 256*P and recommends P32, then a learned
projection. Recheck the source against current main and tokenizer v0; do not
claim the 27 Oct draft is a signed final provider contract. Normalization must
match the provider; no extra variance guard is silently enabled here.

Draft scalar values in common.yaml (LR, routing coefficients, optimizer recipe,
RoPE theta, schedule, precision, budgets and telemetry) are proposals. They are
not taken from V4 and are not claimed to be optimal or approved. Fixed profile
sizes come directly from the supplied Week-2 note. Attention patterns/pass bars
are intentionally new preregistered proposals for team review.
