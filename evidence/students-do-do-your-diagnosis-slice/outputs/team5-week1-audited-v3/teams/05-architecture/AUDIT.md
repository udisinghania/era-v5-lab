# Six-pillar audit v3

Separate research revision based on v2. Earlier suites/evidence remain unchanged. Audit scope is the current user's six-pillar request, not a claim that all additions were instructor-mandated Week 1 production choices.

| Pillar | Implemented and tested contract | Research/external limits |
|---|---|---|
| Curriculum | Exact valid-token budgets, adaptive accumulation, target trimming, smooth aux/temperature/mixture ramps, coupled WSD, document positions/masks, checkpointable slice sampling and held-out excess-loss feedback | Seq length changes at stage boundaries; observed token mixture can differ from sampling probabilities; full DoReMi proxy/reference training not reproduced |
| MoE | Shared experts/dense prefix, switch/bias/hybrid modes, unbiased gate weights, one detached controller commit per global update, padding exclusion, deterministic capacity masks | Dense all-expert reference execution, no sparse/EP kernel; controller uses pre-capacity demand so drops cannot hide imbalance |
| Stability / G4 / scaling | QK norm, smooth optional caps, empirical lookup variance guard, shape-checked provider adapter and width projection, explicit untied/tied factorized head, width init/attention/readout/LR hooks, four optimizer roles | G4 implementation not delivered; no analytic independent-factor variance claim; no certified muP transfer, especially with Muon; expensive optional tied full-vocab output |
| Operational traps | Native/callback RNG isolation, checkpoint model/optimizer/WSD/curriculum/controller/sampler/RNG/history/provenance, separate held-out metrics, explicit G7 pending-size mode | Same-environment bitwise guarantee only; no distributed resume engine; arbitrary custom providers must meet state/checkpoint contract |
| G8 / plan | Exact metric names/formulas/labels, update-level routing aggregation, operational evidence, quantitative arms and budgets | Temporal alarm calibration and TSAI approval remain pending |
| Verification | Existing tests retained with one updated KE shape assertion reflecting newly valid width-adapter behavior; new mathematical/unit and full fresh-process repeat/resume/XAI tests | Fixture learning does not establish capability; real-data step losses need not be monotonic |

Source fidelity: DeepSeek-V3 selection-only-bias idea https://arxiv.org/abs/2412.19437; DoReMi feedback inspiration https://arxiv.org/abs/2305.10429; muP parameterization/coordinate methodology https://github.com/microsoft/mup. Config source comments mark G5 numeric hypotheses. Current Kronecker reference has a deterministic codec and learned projection, not trainable factor A/B; the KE optimizer role names the interface and includes those reference parameters without inventing factors.

G7 --allow-open-production-sizes waives only declared, sourced pending-size nulls, reports them, and validates available non-size contracts. It does not replace unknown dimensions with fictitious values or certify Saturday's production config. Default strict checker still fails until actual values arrive.

Final evidence is evidence/verification.json plus operational_gates/{full_a,full_b,xai_off,resumed}. Final source hashes must match current files. ZIP excludes corpus caches, checkpoints and debug experiments; original source remains unchanged. No PR/push/training campaign is implied.
