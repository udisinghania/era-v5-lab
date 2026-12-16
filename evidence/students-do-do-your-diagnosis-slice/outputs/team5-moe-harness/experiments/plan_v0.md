# Team 5 experiment plan v0 — tiny MoE then approximately 100M TOTAL

Updated 25 October 2026: user completed R0 on the tiny single-GPU setup. Both 500-step runs have byte-identical training/validation traces; see ../TRAINING_REVIEW.md. Other training arms remain pending.

| Arm | Metric | Proposed pass bar | Compute budget |
|---|---|---|---|
| C0 correctness, no optimizer update | Causality, byte mapping, KE/expert forward and gradient references, document windows | All correctness tests pass; deliberately corrupted output fails | Completed locally; no training budget used |
| R0 tiny same-setup repeat | Every step loss_ntp/aux/total loss, fixed validation trace | Two completed runs produce byte-identical traces under the same recorded setup | 2 x 500 steps; provisional 1 GPU-hour TOTAL cap, revise from measured time |
| D0 tiny 1/2/4 GPU distributed comparison | Valid targets, global sample order, losses and gradients | Correct sample/denominator contract; finite losses; proposed cross-setup tolerance 1e-5, revise only with explained numerical evidence | Provisional 1 GPU-hour reservation; only run hardware actually available |
| Z0 ZeRO-3 integration | Same metrics and evidence manifest as D0 | Integration completes and same-setup repeat passes; cross-setup difference reported separately | Provisional 1 GPU-hour reservation, Linux/CUDA required |
| S0 approximately 100M short pilot | Finite loss, expert balance, held-out per-domain loss, peak memory, throughput | Starts/ends without nonfinite states; held-out results and memory evidence recorded; no capability claim from tiny sample | Begin with a brief authorized memory/throughput pilot; maximum 1 GPU-hour before review |

These are reservation caps, not runtime predictions. Physical GPU-hours = GPU count x elapsed wall-clock hours. Current Kaggle allocation is two T4s, not four GPUs. Dataset is the separate 31.66M-content-token multilingual candidate; keep its source restrictions and validation separation. First validation subset is an engineering check; add stratified/full evaluation before architecture-quality decisions. Comparative architectures must use controlled data, token budget, effective batch and precision.

Oct 27 outputs: Team 6 gets runnable harness/small configs and honest verification status; Team 7 gets sourced config/launch interface (checkpoint integration pending); Team 8 gets metric names and definitions (actual logger/alarms pending 29 Oct). Share a specific commit at handoff. Do not report R0/D0/Z0/S0 passed until observed results exist. Oct 31 review covers pending integration and applicable gate rules; this experiment plan does not replace data-rule harm tests.
