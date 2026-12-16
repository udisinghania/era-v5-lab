# G5 final pre-handover configuration audit — 27 October 2026

## Executive verdict

**READY FOR G7 HANDOVER** as a sourced, open-size architecture contract. The executable tiny reference is a separate profile. This verdict does not certify a production trainer, a delivered G4 KE2 implementation, midpoint reconstruction, distributed collectives, or the external G8 logger. Those integrations remain explicitly blocked.

Scope: the workspace checkout `outputs/team5-master-review`, based on remote main snapshot `13bd540944a58b55c936d400d70120f958a38802`. This review does not claim the remote GitHub branch was changed or pushed. Existing teammate submissions remain preserved.

The final source ledger records **235 leaf settings and 28 parent mappings**, each with an inline source. All missing values are among **34 declared, typed open size fields**. The checker uses standard PyYAML plus the standard library, does not import PyTorch, rejects duplicate keys and forged source strings, and validates both base and overlay comments. G5 baseline citations identify local provisional controls rather than masquerading as instructor approval or published experimental evidence.

## Line-by-line gap table

Line numbers and all actual values/sources are in CONFIG_SETTING_LEDGER.md and evidence/signoff/settings_ledger.json. The table below records the actionable findings, including intentional runtime boundaries.

| Section / key | Severity | Exact finding before this pass | Fix / final disposition |
|---|---|---|---|
| Every mapping parent | MAJOR | Leaf sources were checked, parent sources were not enforced | AST traversal now audits container comments too; parent deletion regression added |
| Every scalar/list | MAJOR | A wrong scalar type could enter arithmetic and collapse into a generic CONFIG_ERROR | Independent schema_types.json and preflight checks reject booleans-as-integers, wrong strings/lists, undeclared nulls, nonfinite numbers before arithmetic |
| Source comments | MINOR | Bare source: default/todo could satisfy nonempty-source check | Reject bare placeholder citations; generic experimental labels replaced by G5-Week1-reference-baseline provenance; do not represent these as measured optimal values |
| distributed.zero_stage | MAJOR | null was exempted as a size, although 0/3 is a categorical execution policy | Set production contract default 0, remove from pending_size_fields.json; stage 3 remains a deliberate explicit override and unavailable runtime |
| distributed.ep_size / moe.num_experts | MAJOR | Missing expert-count divisibility check | Enforce E % EP == 0 whenever both values are known |
| model.hidden_size / attention.query_heads | MAJOR | User-required residual-width divisibility was not enforced | Require hidden_size % query_heads == 0; qk_head_dim and v_head_dim remain independently projected widths |
| Partially open production config | MAJOR | Independent data/XAI options (invalid data.mode, zero tap cadence, invalid SAE kind/top-k) could be bypassed by the early pending-size return | Typed preflight plus master checks cover known token IDs, vocabulary, embedding implementation/layout, byte width, scales, buckets, XAI controls, data policies and initialized controls in pending mode; negative pending-mode regressions included |
| tokenizer.bos_id/eos_id/pad_id | MAJOR | Any distinct in-range IDs passed despite corpus constants using the pinned artifact's IDs | Enforce BOS=130725, EOS=36, PAD=130726; SHA format and pinned vocabulary validated; train checks artifact hash |
| model.init_std | MINOR | Normal initialization std 0.02 was Python-only | Expose default 0.02 and validate positive finite bound; runtime reads it |
| attention.diff_lambda_* | MINOR | Differential lambda initialization/depth schedule used hidden 0.8/0.6/0.3/0.1 controls | Expose four fields with bounds; model uses them; existing default numerical behavior preserved |
| explainability.sae_probe.seed | MINOR | Isolated reference SAE seed 1729 was Python-only | Expose and validate seed; private generator uses seed + tap width; API default remains backward compatible |
| embedding codec construction | MINOR | mode, char_dim, inner normalizations, projection initializer came from implicit vendored defaults | Expose codec_mode, char_dim, length_normalize, z_normalize, projection_init and pass them explicitly; preserve existing behavior |
| embedding.ke2.status / model provider | MAJOR | A delivered status could still instantiate reference_v1 silently when no provider was passed | Model rejects delivered status without explicit embedding_provider; --require-executable accepts only reference_only through the current CLI |
| research_moe.yaml parents | MAJOR | New parent enforcement uncovered three missing comments (data, explainability, training) | Add sources and add all-shipped-overrides validation regression |
| embeddings_ke2 vs embedding naming | MINOR | Requested name embeddings_ke2.ke2_output_dim does not exist; KE shape lives at embedding.ke2.output_dim | Publish canonical mapping below; keep existing schema stable rather than introduce a third disagreeing alias. Do not claim an external G4 schema was received |
| G4 provider / dimensions | MAJOR | No supplied final G4 shape/module contract | External pending integration. Shape adapter supports an injected [B,T,H] provider, but config alone cannot supply an absent module or guarantee arbitrary G4 state layout |
| reversibility.* | MAJOR | Midpoint is a declared contract, not executable inversion/backward | Remains disabled; runtime and executable checker reject enabling it; REV-1 is blocked pending equations, inverse and independent gradient/reconstruction tests |
| distributed.* / precision.* | MAJOR | Broad contracts could be confused with implemented ZeRO-3, expert sharding or mixed precision | Keep enforced capability guards: single process, DP/EP/TP/CP=1, stage0, FP32 and TF32 off. Actual distributed/precision arms remain BLOCKED |
| data_curriculum.global_tokens_per_step | MAJOR | A padded-slot divisibility assertion would reject tiny budget18 versus batch2*seq64=128 | Existing contract counts VALID TARGETS. Final targets are trimmed and loss is normalized by exact budget. Do not claim fixed-slot divisibility or a fixed microbatch count. See token-budget qualification below |
| optimizer.mup_* | MAJOR | Width hooks could be mistaken for proven maximal-update parameterization transfer | Keep explicit muP-inspired label; coordinate and transfer experiments must pass before production adoption; no unsupported transfer claim |
| G8 logger / alarms | MAJOR | Native monitoring exists, but no external G8 module or calibrated 3000-value detector supplied | Hand over canonical names/units/cadence and sample metrics now. External logger/temporal threshold calibration remains pending 29 Oct |
| Hybrid local/global + cross-layer sharing | MAJOR | Local-owner cache truncation is not certified for a global follower | Checker rejects hybrid mechanism with kv_sharing_group_size>1; sharing remains available in separately verified uniform mechanisms |
| Experiment metric names | MINOR | Some plans refer to independent error, memory, norm or communication observations absent from metrics.jsonl | Distinguish emitted G8 names from experiment artifact measurements and blocked-backend timers. No promise of automatic emission of every secondary observation |

## Cross-team contracts

**G4 canonical mapping:** output dimension = `embedding.ke2.output_dim`; vocabulary = `tokenizer.vocab_size` and padded vocabulary = `tokenizer.padded_vocab_size`; normalization = `embedding.ke2_variance_norm`; scaling = `embedding.ke2_embed_scale`; shape adapter = `embedding.ke2_projection_adapter`; head mode = `embeddings_ke2.lm_head_mode`. `embedding.output_dim` is the post-adapter width alias and must equal model.hidden_size. Updating widths is configuration-only for an already compatible provider; implementing/registering the actual absent provider is separate work. The adapter centers and normalizes lookup outputs; it is NOT a derived Kronecker-factor variance formula. The factorized head currently constructs vocabulary chunks of actual lookup vectors; it is NOT a fused G4 factorized decoder kernel.

**G6:** every tiny leaf is a known base leaf, with compatible scalar types; all shipped overlays are checked. `train.py --seed 1234` finds bundled assets/tokenizer.json relative to its own file. No machine-specific tokenizer or data path is required. A real run must override the fixture through --data-path and pin an independent holdout. Tiny is 14,415,968 total parameters; it is neither the 100M Kaggle bundle nor a production size proposal.

**G7:** standard yaml.safe_load parses the file; no custom tags are used. Zero-flag CLI exits0, lists each WAITING size, and says NOT a runnable production configuration. --strict rejects unresolved values. --override tiny_moe.yaml resolves every pending value. Dependency: PyYAML must be installed from requirements.txt; “fresh environment” does not mean Python includes PyYAML by default.

**G8:** loss/ce is nats per valid target; loss/total includes weighted auxiliary objectives; raw auxiliaries remain separately named. train/perplexity=exp(train CE); val/perplexity and eval/perplexity aliases are heldout CE-only; BPB is NLL/(ln2*exact scored bytes). evaluation.eval_every_steps controls holdout cadence; training.flush_every=10 controls file flushing; XAI taps and lens each have their own cadence plus step1. Native monitoring thresholds are provisional diagnostics, not calibrated incident probabilities. Metrics contracts explicitly label layer nesting, aliases, omitted XAI fields and future-only reversible metrics.

## Invariants and supported boundaries

Tiny: hidden96 / 3 query heads =32, KV heads1, QK32 and V32; rotary width32 even. FFN widths192 align to32. MLA content24 + rotary8 =32, latent/query ranks16. E8, top-k2, shared1, dense prefix0, MoE frequency1; topk grouping1/1. first_k_dense_replace may equal num_layers only to express the explicit all-dense MO-0 control; requiring strictly less would remove that intended control. Fractions .1+.7+.2=1 and per-stage mixture [1] sums1. Tiny context lengths64/64/64 and theta1e6 throughout. DP/EP/TP/CP product1 and E8 divisible by EP1. Params/router/loss are float32. Peri-norm and all six attention families have reference forward/backward tests; asymmetric value channels have tests. No published-kernel equivalence or speed claim follows from these reference implementations.

The standalone production file cannot satisfy numerical invariants for unknown dimensions today: these checks are explicitly deferred. This is expected pending-data behavior, not an assertion that all unknown future sizes are compatible. The 4D world size is derived as DP*EP*TP*CP; no expected cluster world size has been delivered to compare against. Runtime rejects a nontrivial product rather than silently accepting it.

**Token-budget qualification:** the requested formula `budget % (micro_batch_size * seq_len * dp_size) == 0` applies to full padded batches. This implementation uses variable document windows and exact valid-token budget, so that formula is not its invariant. Budget18 is deliberately smaller than padded128 in the tiny fixture. token_budget_batch truncates only the last target rows; train accumulates until seen==budget and divides summed CE by budget. Tests cover changing context lengths, exact token/byte counts, and sampler resume. Calling actual microbatch count “a statically derived grad_accum_steps” would be false. A future full-packed-slot backend needs its own explicit budget-unit setting and divisibility check.

## Dead/contract keys and hardcoded constants

The exhaustive field ledger is CONFIG_SETTING_LEDGER.md. Two descriptive metadata leaves have no execution effect: meta.target and tokenizer.identifier. They are not architecture controls; the pinned SHA is enforced separately. Fixed capability fields, aliases and pending contracts are listed there individually; treating them as functional switches would be misleading. Every leaf receives source/type validation, so no unknown/unvalidated YAML option is silently accepted.

| Python constant / policy | Location | Disposition |
|---|---|---|
| Normal init std .02 | model.py | Moved to model.init_std |
| Differential lambda .8/.6/.3 and parameter std .1 | model.py | Moved to attention.diff_lambda_* |
| Isolated probe seed1729 (+tap width) | model.py | Configurable explainability.sae_probe.seed; backward-compatible constructor default remains |
| Kronecker dynamic/256/normal/length+z normalization | model.py and vendored constructor | Explicit embedding settings now passed; codec alphabet256 fixed by byte semantics |
| Muon coefficients3.4445,-4.775,2.0315 | optimizers.py | Algorithm polynomial constants; intentionally not tuneable hyperparameters. Changing them defines a different optimizer reference |
| 1e-30 probability/log floor | model.py, input_utils.py, train.py | FP32-safe numerical guard, not an experiment LR/epsilon. Distinct from configured RMSNorm and optimizer eps |
| 1e-12 diagnostic denominator | model.py, monitoring.py | Stable division for ratios/z-scores; diagnostic numerical floor, not a trainable regularizer |
| -100 | model.py/input_utils.py | PyTorch ignore-index protocol for unscored targets; not a vocabulary token |
| 131072, BOS130725/EOS36/PAD130726, max bytes32 | input_utils.py | Explicit pinned-tokenizer contract now checked; alternative tokenizer requires codec review, not arbitrary value editing |
| torch.set_num_threads(1), deterministic flags | train.py | Reference reproducibility execution policy; not a production throughput configuration |
| Four short fixture strings and labels slice_0 | train.py/input_utils.py | Verification-only data; real data and labels are configurable; no domain coupling |
| Automatic holdout max(1, unique_documents//5) | input_utils.document_split | Fixed20% document-hash split when validation_dataset_path=auto_split; use explicit validation path for a specified holdout; optional future schema field noted below |
| <u4, four bytes/id, little endian | input_utils.py | .bin wire format, sidecar dtype/fingerprint checked; not a tunable model size |
| Decimal1e9 conversion and ln2 | train.py | GB unit conversion and nats-to-bits identity; do not expose as experimental hyperparameters |
| Float64 sampler probabilities, stable argsort, epsilon defaults in APIs | input_utils.py/model.py | Deterministic reference implementation choices; configurable training controls are read from resolved config |

For completeness, evidence/signoff/numeric_literals.csv indexes EVERY numeric literal occurrence (444 before any future source changes) in the four requested Python modules, including indices, array shapes, loop counters, algorithm constants and guards. A raw literal inventory is not a claim that all444 numbers should become YAML fields.

## Possible Week2–4 additions before the freeze

These are prospective additive schema changes, not silently implemented options: explicit G4 provider identity/version/factor geometry and decoder contract; approved midpoint equations/backward/reconstruction protocol; actual distributed backend/world-size/rank ownership and process groups; mixed-precision scaler/reduction semantics; YaRN parameters if independently implemented; FIM marker IDs and transforms; explicit train/holdout objective treatment of EOS; configurable automatic validation fraction; full-packed-slot token-budget mode; trained-SAE checkpoint format per tap; and true muP base-shape/coordinate checks. None is necessary to run today's sourced tiny handover. Adopting one requires code, negative tests, a schema revision and rerun gates; adding a decorative key today would not avoid that work.

## Open fields and owners

The following are all34 null leaves. Zero stage is no longer among them. G4 output shape is due27 Oct; the rest are production dimension/buffer/topology budget decisions, generally completed with TSAI/G7 by31 Oct. Do not label G4's earlier dependency as a received Oct31 size.

| Open key | Owner / nature |
|---|---|
| `embedding.output_dim` | TSAI/G5 production dimension or token budget, due31 Oct |
| `embedding.ke2.output_dim` | G4 lookup output width, due27 Oct |
| `model.d_ff` | TSAI/G5 production dimension or token budget, due31 Oct |
| `model.hidden_size` | TSAI/G5 production dimension or token budget, due31 Oct |
| `model.num_layers` | TSAI/G5 production dimension or token budget, due31 Oct |
| `attention.v_head_dim` | TSAI/G5 production dimension or token budget, due31 Oct |
| `attention.kv_lora_rank` | TSAI/G5 production dimension or token budget, due31 Oct |
| `attention.q_lora_rank` | TSAI/G5 production dimension or token budget, due31 Oct |
| `attention.qk_nope_head_dim` | TSAI/G5 production dimension or token budget, due31 Oct |
| `attention.qk_rope_head_dim` | TSAI/G5 production dimension or token budget, due31 Oct |
| `attention.sliding_window_size` | TSAI/G5 production dimension or token budget, due31 Oct |
| `attention.rope_scaling.original_max_position_embeddings` | TSAI/G5 production dimension or token budget, due31 Oct |
| `attention.query_heads` | TSAI/G5 production dimension or token budget, due31 Oct |
| `attention.kv_heads` | TSAI/G5 production dimension or token budget, due31 Oct |
| `attention.qk_head_dim` | TSAI/G5 production dimension or token budget, due31 Oct |
| `moe.num_shared_experts` | TSAI/G5 production dimension or token budget, due31 Oct |
| `moe.num_experts` | TSAI/G5 production dimension or token budget, due31 Oct |
| `moe.num_experts_per_tok` | TSAI/G5 production dimension or token budget, due31 Oct |
| `moe.shared_experts` | TSAI/G5 production dimension or token budget, due31 Oct |
| `moe.moe_intermediate_size` | TSAI/G5 production dimension or token budget, due31 Oct |
| `moe.shared_intermediate_size` | TSAI/G5 production dimension or token budget, due31 Oct |
| `moe.latent_size` | TSAI/G5 production dimension or token budget, due31 Oct |
| `training.sequence_length` | TSAI/G5 production dimension or token budget, due31 Oct |
| `distributed.dp_size` | G7 parallel topology/buffer size |
| `distributed.ep_size` | G7 parallel topology/buffer size |
| `distributed.tp_size` | G7 parallel topology/buffer size |
| `distributed.cp_size` | G7 parallel topology/buffer size |
| `distributed.stage3_param_persistence_threshold` | G7 parallel topology/buffer size |
| `distributed.reduce_bucket_size_elements` | G7 parallel topology/buffer size |
| `distributed.stage3_prefetch_bucket_size_elements` | G7 parallel topology/buffer size |
| `data_curriculum.global_tokens_per_step` | TSAI/G5 production dimension or token budget, due31 Oct |
| `data_curriculum.stage_1_warmup.seq_len` | TSAI/G5 production dimension or token budget, due31 Oct |
| `data_curriculum.stage_2_main.seq_len` | TSAI/G5 production dimension or token budget, due31 Oct |
| `data_curriculum.stage_3_anneal.seq_len` | TSAI/G5 production dimension or token budget, due31 Oct |

## Verification proof

Exact commands, exit codes and unedited logs are under evidence/signoff/. Current-proof summary is verification.json there; historical evidence elsewhere is not a replacement. Final results are inserted after the last run. Compare loss.txt/total_loss.txt, not console summaries or metrics.jsonl with wall-clock timing fields. The root VERIFICATION.md points to the current proof.

Final proof: **104 tests passed, zero skips; both config commands zero errors; CPU and CUDA repeat/resume/XAI empty diffs; all30 CE and total-loss steps decrease; zero NaNs.** See VERIFICATION.md for exact outputs.
