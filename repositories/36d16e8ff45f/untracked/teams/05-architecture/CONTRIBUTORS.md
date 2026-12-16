# Contribution and provenance map

Upstream repository snapshot: udisinghania/ERA_V5_Architecture at **13bd540944a58b55c936d400d70120f958a38802** (main). Teammate identifiers below are from folder names, Git author records and README headers. This master is a synthesis, not a claim that one author implemented every module. Original folders remain intact.

| Master component | Contribution | Upstream credit |
|---|---|---|
| configs/config_v0.yaml; schema_fields.json; pending_size_fields.json | Architecture/KV/KE2/precision/curriculum/checkpoint/XAI schema and explicit size registry; new monitoring/dispatch fields are G5 synthesis | Udit Singhania, 71ec8b6, Udit/configs and Udit/harness |
| harness/source_audit.py | Quote-safe YAML AST spans, duplicate/recursive-alias rejection and literal source comments | Udit Singhania, 71ec8b6 |
| harness/check_config.py | Udit architectural invariants; explicit WAITING/default-zero handover semantics motivated by all three other validators; strict runtime path remains distinct | Udit; Deepjyoti Saha 9367082; Revant Gupta 9aa4fcf; Shivanshu Thapliyal (shivman) 13bd540 |
| harness/model.py backbone/attention/XAI/KE2 | GQA/MHA/MQA/MLA/hybrid/differential reference attention, adapters, capacity/shared/dense-prefix options, muP-inspired hooks, detached/RNG-isolated SAE interface | Udit Singhania, 71ec8b6; local audited v3-attention matches the repo core |
| harness/model.py selected_slot_dispatch and aux_loss_scope | Adapted unique per-(token,choice) slot writes from Deepjyoti's MoE; extended with padding/capacity/latent support and empty-expert graph participation; sequence objective also motivated by Revant | Deepjyoti Saha, 9367082, deepjyotisaha/harness/model.py; Revant Gupta, 9aa4fcf, revantg/harness/model.py |
| harness/model.py router diagnostics and max attention logit | Intervention rate, score entropy, selected mass and sampled attention-logit magnitude; masked, eager master implementation | Revant Gupta, 9aa4fcf, model.py/train.py/review |
| harness/monitoring.py | Checkpointed loss-history/EMA diagnostics with warmup and sustained imbalance; native deterministic rewrite, not copied stale thresholds as approved facts | Revant Gupta, 9aa4fcf; master tests calibrate mechanics only |
| harness/train.py | Udit exact target accounting/checkpoints/curriculum; bundled-tokenizer/default CLI; agreed six aliases; slice metrics and global-vs-macro BPB distinction | Udit; CLI minimalism inspired by Shivanshu; metrics from all four; Revant fixed-holdout review C1b |
| harness/seed_test.py; loss_hex.txt | Fresh-process positive/negative seed control and exact hexadecimal companion trace | Deepjyoti Saha, 9367082, seed_test.py/train.py; Shivanshu distinct-batch smoke motivation |
| harness/input_utils.py; optimizers.py; vendor | Pinned tokenizer, exact ByteLevel inversion, disk-backed corpus, WSD and explicit four optimizer roles; fixed_eval_indices adds seed-independent slice coverage | Udit; fixed-evaluation requirement motivated by Revant review; Kronecker original authors credited in vendor license/provenance |
| experiments/plan_v0.md | Unified 42-arm plan: Udit operational/architecture/XAI ideas + Revant's detailed matched-capacity/optimizer/layout/scaling protocol + Deepjyoti MoE/MTP ideas + Shivanshu smoke gates | All four; individual arm sources retained |
| tests and evidence | Original Udit regressions preserved; source-safe CLI, adopted slot/aux mathematics, monitor-state tests and fresh verification added | Udit baseline; master synthesis tests |

Not merged into the stable runtime: Revant's TP/PP/ZeRO-1 backend (valuable separate implementation; no Linux multi-GPU runtime available locally to certify a combined backend), Deepjyoti's V4-derived production defaults and alternate 7,911-token tokenizer, Shivanshu's synthetic64-token tokenizer substitute, historical BPB numbers with a changed denominator, or unsupported precision/YaRN/reversibility switches. These are documented boundaries, not judgments about contributors' research value.

No separately named `team5-week1-audited-v3_2` artifact was found in the repository/workspace. The actual Udit source and local `team5-week1-audited-v3-attention` suite were compared by hash. Both deleted Udit README/AUDIT files remain discoverable in Git history. All figures in this release distinguish new reruns, adapted-fixture probes, recorded historical evidence and proposed work.


Reversibility contract update (27 Oct): see REVERSIBILITY.md. Midpoint is represented as the instructor-accepted target, disabled in execution pending approved equations/inverse/backward. This adds12 sourced settings and the blocked REV-1 experiment; it is not an implementation of reversible training. Verification provenance before and after this additive update is explicitly separated.
