# Complete config setting and source ledger

Every parent and leaf is recorded below. Runtime-control evidence is a literal-key index, not a claim that all alternatives are active in the tiny profile. Dynamic loop reads are included in the companion source. Contract/alias rows have no independent architectural effect. Metadata is intentionally descriptive.

| Line | Key | Default | Role | Source | Python evidence / qualification |
|---:|---|---|---|---|---|
| 2 | `meta` | mapping | grouping | G5 master schema grouping of the sourced settings below | See runtime key/loop evidence; values may be inactive for the selected mechanism or disabled probe. |
| 3 | `meta.schema_version` | 1 | validated_contract_or_alias | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | Schema version, enforced; not an architecture switch. |
| 4 | `meta.profile` | "production_open" | validated_contract_or_alias | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | Validator profile and fixture/research gate. |
| 5 | `meta.target` | "general_purpose" | descriptive_metadata | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | Descriptive metadata; no domain-specific behavior (intentionally). |
| 6 | `tokenizer` | mapping | grouping | G5 master schema grouping of the sourced settings below | See runtime key/loop evidence; values may be inactive for the selected mechanism or disabled probe. |
| 7 | `tokenizer.identifier` | "theschoolofai/BrahmicTokenizer-131K" | descriptive_metadata | BrahmicTokenizer-131K pinned local artifact audit; instructor G6 tokenizer clarification | Artifact label only; SHA256 is authoritative at runtime. |
| 8 | `tokenizer.sha256` | "01d968a7970b029c071b29f060abf6104b66168dedf2ff3b1a0290a545739fff" | runtime_control | BrahmicTokenizer-131K pinned local artifact audit; instructor G6 tokenizer clarification | check_config.py:312; input_utils.py:49,52,117,122; train.py:37 |
| 9 | `tokenizer.vocab_size` | 131072 | runtime_control | BrahmicTokenizer-131K pinned local artifact audit; instructor G6 tokenizer clarification | check_config.py:61,62,265,266,268,314; model.py:232,251,265,295 |
| 10 | `tokenizer.pad_multiple` | 128 | validated_contract_or_alias | BrahmicTokenizer-131K pinned local artifact audit; instructor G6 tokenizer clarification | Alignment validation only; padded_vocab_size controls actual head width. |
| 11 | `tokenizer.padded_vocab_size` | 131072 | runtime_control | BrahmicTokenizer-131K pinned local artifact audit; instructor G6 tokenizer clarification | check_config.py:61,265,266; model.py:238 |
| 12 | `tokenizer.bos_id` | 130725 | runtime_control | BrahmicTokenizer-131K pinned local artifact audit; instructor G6 tokenizer clarification | check_config.py:62,267,311; model.py:280 |
| 13 | `tokenizer.eos_id` | 36 | runtime_control | BrahmicTokenizer-131K pinned local artifact audit; instructor G6 tokenizer clarification | check_config.py:62,267,311; model.py:280 |
| 14 | `tokenizer.pad_id` | 130726 | runtime_control | BrahmicTokenizer-131K pinned local artifact audit; instructor G6 tokenizer clarification | check_config.py:62,267,311; model.py:277 |
| 15 | `embedding` | mapping | grouping | G5 master schema grouping of the sourced settings below | See runtime key/loop evidence; values may be inactive for the selected mechanism or disabled probe. |
| 16 | `embedding.type` | "kronecker" | validated_contract_or_alias | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | Only kronecker accepted; enforced fixed capability. |
| 17 | `embedding.ke2_variance_norm` | true | runtime_control | User variance guard; per-token output second-moment normalization, not a claimed G4 factor formula | check_config.py:187; model.py:390 |
| 18 | `embedding.ke2_embed_scale` | 1.0 | runtime_control | G5 explicit scale after lookup normalization | check_config.py:187; model.py:392 |
| 19 | `embedding.ke2_projection_adapter` | "linear_if_needed" | runtime_control | User G4 interface fallback; actual KE2 module pending | check_config.py:65,187,273; model.py:385 |
| 20 | `embedding.output_scale` | 1.0 | runtime_control | G5 explicit Kronecker output scaling control; compare 1 vs sqrt(hidden_size) independently | check_config.py:63,319; model.py:254,281 |
| 21 | `embedding.implementation` | "reference_v1" | validated_contract_or_alias | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | Only vendored reference_v1 accepted; not a G4 module loader. |
| 22 | `embedding.codec_mode` | "dynamic" | runtime_control | Vendored KroneckerEmbedding reference_v1 constructor; explicit existing behavior | check_config.py:310; model.py:236 |
| 23 | `embedding.char_dim` | 256 | runtime_control | Kronecker byte-alphabet contract; fixed byte alphabet, not a tunable vocabulary | check_config.py:310; model.py:236 |
| 24 | `embedding.length_normalize` | true | runtime_control | Vendored KroneckerEmbedding reference_v1 constructor; explicit existing behavior | model.py:236 |
| 25 | `embedding.z_normalize` | true | runtime_control | Vendored KroneckerEmbedding reference_v1 constructor; explicit existing behavior | model.py:236 |
| 26 | `embedding.projection_init` | "normal" | runtime_control | Vendored KroneckerEmbedding reference_v1 constructor; normal std=1/sqrt(codec width) | check_config.py:310; model.py:236 |
| 27 | `embedding.pos_dim` | 32 | runtime_control | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | check_config.py:307; model.py:232 |
| 28 | `embedding.output_dim` | null | validated_contract_or_alias | TSAI size injection 31 Oct; null is deliberately reported until resolved | Validator alias for post-adapter model width; runtime uses model.hidden_size. |
| 29 | `embedding.ke2` | mapping | grouping | G5 master schema grouping of the sourced settings below | See runtime key/loop evidence; values may be inactive for the selected mechanism or disabled probe. |
| 30 | `embedding.ke2.status` | "pending_g4" | runtime_control | G4-KE2-spec due 27 Oct; pending, not inferred | check_config.py:67,69,309,382; model.py:234; train.py:184,186 |
| 31 | `embedding.ke2.layout` | "batch_sequence_hidden" | validated_contract_or_alias | G4-KE2-spec due 27 Oct; pending, not inferred | Only batch_sequence_hidden supported; enforced interface. |
| 32 | `embedding.ke2.output_dim` | null | runtime_control | G4-KE2-spec due 27 Oct; pending, not inferred | check_config.py:64,65,271,272,273,338; model.py:236,237 |
| 33 | `embedding.ke2.adapter` | "none" | validated_contract_or_alias | G4-KE2-spec due 27 Oct; pending, not inferred | Legacy alias fixed to none; actual projection is ke2_projection_adapter. |
| 34 | `model` | mapping | grouping | G5 master schema grouping of the sourced settings below | See runtime key/loop evidence; values may be inactive for the selected mechanism or disabled probe. |
| 35 | `model.init_std` | 0.02 | runtime_control | G5-Week1-reference-baseline; existing normal initialization exposed for controlled ablation | check_config.py:303; model.py:44,45,242 |
| 36 | `model.d_ff` | null | runtime_control | TSAI dense FFN width pending 31 Oct; separate from routed expert width | check_config.py:210; model.py:395 |
| 37 | `model.ffn_multiple_of` | 32 | validated_contract_or_alias | G5 explicit FFN alignment control | FFN alignment constraint only; concrete FFN widths instantiate layers. |
| 38 | `model.residual_init_scale_mode` | "none" | runtime_control | G5 control; depth_scaled applies 1/sqrt(2*num_layers) to residual output matrices | check_config.py:208; model.py:243 |
| 39 | `model.hidden_size` | null | runtime_control | TSAI size injection 31 Oct; null is deliberately reported until resolved | check_config.py:52,64,65,271,272,273,301,302; model.py:25,152,213,232,258,395; optimizers.py:38 |
| 40 | `model.num_layers` | null | runtime_control | TSAI size injection 31 Oct; null is deliberately reported until resolved | check_config.py:52,183,221,287,288; model.py:238,243 |
| 41 | `model.norm_eps` | 1e-06 | runtime_control | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | check_config.py:71,158; model.py:25,213,238,384 |
| 42 | `model.norm_type` | "rmsnorm" | validated_contract_or_alias | G5 normalization variant; instructor accepted pre-norm placement, not a mandated norm type | Only RMSNorm implemented; validator-enforced capability. |
| 43 | `model.norm_placement` | "pre_norm" | validated_contract_or_alias | Instructor G6 accepted pre-norm architecture clarification | pre_norm/peri_norm changes block normalization. |
| 44 | `model.norm_gain` | true | validated_contract_or_alias | Instructor G6 clarification: Muon internal matrices; AdamW embedding/head/norm/bias; retain gains | Must remain true; gain parameters retained. |
| 45 | `model.residual` | "standard" | validated_contract_or_alias | G5 executable residual baseline; reversible target/settings are in reversibility, pending G6 equations | Only standard executable; midpoint is pending in reversibility. |
| 46 | `reversibility` | mapping | grouping | Instructor accepted G6 midpoint direction; G5 explicit pending implementation contract | See runtime key/loop evidence; values may be inactive for the selected mechanism or disabled probe. |
| 47 | `reversibility.enabled` | false | runtime_control | G5 safe executable default; no approved midpoint equations or inverse/backward implementation delivered | check_config.py:105,114,118,122,281,283,330,342; model.py:230,313,350,365; input_utils.py:202,216; train.py:68,75,76,132; monitoring.py:14 |
| 48 | `reversibility.method` | "midpoint" | validated_contract_or_alias | Instructor G6 architecture clarification accepted midpoint; target, not an implemented runtime | Pending reconstruction/backward contract; validated, no reversible computation. |
| 49 | `reversibility.contract_status` | "pending_equations" | validated_contract_or_alias | G5/G6 midpoint equations and state-reconstruction contract not yet supplied | Pending reconstruction/backward contract; validated, no reversible computation. |
| 50 | `reversibility.equations_ref` | "pending_g6_midpoint_contract" | validated_contract_or_alias | G5 explicit placeholder; do not infer midpoint equations from another reversible method | Pending reconstruction/backward contract; validated, no reversible computation. |
| 51 | `reversibility.segment_layers` | 1 | validated_contract_or_alias | G5 provisional segment boundary unit for future memory/recompute experiments, not a TSAI size decision | Pending reconstruction/backward contract; validated, no reversible computation. |
| 52 | `reversibility.preserve_rng_state` | true | validated_contract_or_alias | G5 same-seed reconstruction/recompute requirement; G6 to validate replay contract | Pending reconstruction/backward contract; validated, no reversible computation. |
| 53 | `reversibility.count_router_updates_once` | true | validated_contract_or_alias | G5 MoE controller invariant; backward recomputation must not duplicate routing counts or bias updates | Pending reconstruction/backward contract; validated, no reversible computation. |
| 54 | `reversibility.reconstruction_dtype` | "float32" | validated_contract_or_alias | G5 FP32 reference contract; lower precision needs separate reconstruction/error measurements | Pending reconstruction/backward contract; validated, no reversible computation. |
| 55 | `reversibility.reconstruction_rtol` | 1e-05 | validated_contract_or_alias | G5 provisional reconstruction acceptance bar inspired by G6 FP32 correctness tolerance | Pending reconstruction/backward contract; validated, no reversible computation. |
| 56 | `reversibility.reconstruction_atol` | 1e-06 | validated_contract_or_alias | G5 provisional near-zero reconstruction tolerance, requires G6 approval | Pending reconstruction/backward contract; validated, no reversible computation. |
| 57 | `reversibility.gradient_rtol` | 1e-05 | validated_contract_or_alias | G5 provisional explicit-backward versus ordinary-autograd comparison bar | Pending reconstruction/backward contract; validated, no reversible computation. |
| 58 | `reversibility.gradient_atol` | 1e-06 | validated_contract_or_alias | G5 provisional near-zero gradient comparison tolerance, requires G6 approval | Pending reconstruction/backward contract; validated, no reversible computation. |
| 59 | `attention` | mapping | grouping | G5 master schema grouping of the sourced settings below | See runtime key/loop evidence; values may be inactive for the selected mechanism or disabled probe. |
| 60 | `attention.diff_lambda_init_base` | 0.8 | runtime_control | G5 differential-attention reference depth schedule, exposed from existing implementation | check_config.py:305; model.py:42 |
| 61 | `attention.diff_lambda_decay_scale` | 0.6 | runtime_control | G5 differential-attention reference depth schedule | check_config.py:304,305; model.py:42 |
| 62 | `attention.diff_lambda_decay_rate` | 0.3 | runtime_control | G5 differential-attention reference depth schedule | check_config.py:304; model.py:42 |
| 63 | `attention.diff_lambda_param_std` | 0.1 | runtime_control | G5 differential-attention reference initialization | check_config.py:304; model.py:42 |
| 64 | `attention.v_head_dim` | null | runtime_control | TSAI independent value-channel geometry pending 31 Oct | check_config.py:216; model.py:26 |
| 65 | `attention.kv_lora_rank` | null | runtime_control | G5 MLA rank sizing pending; DeepSeek-V2 https://arxiv.org/abs/2405.04434 | check_config.py:216,224; model.py:31 |
| 66 | `attention.q_lora_rank` | null | runtime_control | G5 MLA query bottleneck sizing pending | check_config.py:216,224; model.py:31 |
| 67 | `attention.qk_nope_head_dim` | null | runtime_control | G5 MLA nonrotary QK channels pending | check_config.py:224,225,226,335; model.py:31 |
| 68 | `attention.qk_rope_head_dim` | null | runtime_control | G5 MLA shared rotary-key channels pending | check_config.py:216,224,226; model.py:28,31 |
| 69 | `attention.sliding_window_size` | null | runtime_control | TSAI/G5 context budget pending; Gemma-3 hybrid inspiration | check_config.py:216; model.py:91,121 |
| 70 | `attention.global_attn_every_n_layers` | 2 | runtime_control | G5 tiny local/global interleave control, not copied production ratio | check_config.py:218; model.py:27 |
| 71 | `attention.num_sink_tokens` | 0 | runtime_control | G5 disabled learned null-KV slots by default; optional trainable per-head sink vectors | check_config.py:219; model.py:26 |
| 72 | `attention.kv_sharing_group_size` | 1 | runtime_control | G5 no cross-layer KV reuse in control; >1 reuses owner KV within layer groups | check_config.py:220,221,337; model.py:26 |
| 73 | `attention.partial_rotary_factor` | 1.0 | runtime_control | G5 full-RoPE reference; MLA uses its explicit rotary dimension | check_config.py:57,222,228; model.py:28 |
| 74 | `attention.rope_scaling` | mapping | grouping | G5 master schema grouping of the sourced settings below | See runtime key/loop evidence; values may be inactive for the selected mechanism or disabled probe. |
| 75 | `attention.rope_scaling.type` | "none" | runtime_control | G5 supported reference variants none/linear; other methods rejected | check_config.py:68,86,146,159,192,193,229; model.py:51,152; optimizers.py:67; input_utils.py:11 |
| 76 | `attention.rope_scaling.factor` | 1.0 | runtime_control | G5 linear position interpolation control | check_config.py:229; model.py:51; optimizers.py:80 |
| 77 | `attention.rope_scaling.original_max_position_embeddings` | null | runtime_control | TSAI context sizing pending | check_config.py:230; model.py:113 |
| 78 | `attention.mechanism` | "gqa" | runtime_control | Instructor G6 accepted architecture clarification | check_config.py:56,57,84,145,203,204,205,206; model.py:26,62 |
| 79 | `attention.query_heads` | null | runtime_control | TSAI size injection 31 Oct; null is deliberately reported until resolved | check_config.py:52,56,204,206,301,302; model.py:26 |
| 80 | `attention.kv_heads` | null | runtime_control | TSAI size injection 31 Oct; null is deliberately reported until resolved | check_config.py:52,56,204,205,206; model.py:26 |
| 81 | `attention.qk_head_dim` | null | runtime_control | TSAI size injection 31 Oct; null is deliberately reported until resolved | check_config.py:52,55,57,216,226,227,228; model.py:26 |
| 82 | `attention.rope_theta` | 1000000.0 | runtime_control | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | check_config.py:85,109,145,170,172; model.py:26; input_utils.py:202; train.py:76,129,154 |
| 83 | `attention.use_qk_norm` | true | runtime_control | User RMSNorm Q/K before RoPE requirement; alias must match qk_norm | check_config.py:185; model.py:29 |
| 84 | `attention.attn_logit_softcapping` | 0.0 | runtime_control | G5 disabled control; positive C applies C*tanh(logits/C) | check_config.py:186; model.py:26 |
| 85 | `attention.qk_norm` | true | validated_contract_or_alias | Session 15 V5 decisions; current user specification | Validated alias of use_qk_norm, not a second toggle. |
| 86 | `attention.dropout` | 0.0 | validated_contract_or_alias | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | Must be zero for this reference; no dropout runtime implemented. |
| 87 | `attention.bias` | false | validated_contract_or_alias | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | Must be false; no ignored arbitrary attention biases. |
| 88 | `moe` | mapping | grouping | G5 master schema grouping of the sourced settings below | See runtime key/loop evidence; values may be inactive for the selected mechanism or disabled probe. |
| 89 | `moe.dispatch_impl` | "dense_reference" | runtime_control | Udit fixed-order baseline; optional slot_reference adapted from Deepjyoti Saha model.py at 9367082 | check_config.py:274; model.py:176 |
| 90 | `moe.aux_loss_scope` | "batch" | runtime_control | G5 control; sequence alternative adapted from Deepjyoti Saha and Revant Gupta | check_config.py:275; model.py:187 |
| 91 | `moe.moe_layer_freq` | 1 | runtime_control | G5 uniform MoE control; routed once per this many layers after dense prefix | check_config.py:212; model.py:213 |
| 92 | `moe.n_group` | 1 | runtime_control | G5 expert grouping control; selection-only group filtering | check_config.py:214,215; model.py:160 |
| 93 | `moe.topk_group` | 1 | runtime_control | G5 all groups available in default single-group topology | check_config.py:214,215; model.py:162 |
| 94 | `moe.activation` | "swiglu" | validated_contract_or_alias | Current user architecture requirement; G5 reference expert implementation | Only SwiGLU accepted; expert activation is fixed, not an arbitrary runtime selector. |
| 95 | `moe.scoring_func` | "softmax" | runtime_control | G5 explicit router reference hypothesis, not production selection | check_config.py:82,146,213; model.py:160,186 |
| 96 | `moe.type` | "standard" | runtime_control | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | check_config.py:68,86,146,159,192,193,229; model.py:51,152; optimizers.py:67; input_utils.py:11 |
| 97 | `moe.num_shared_experts` | null | validated_contract_or_alias | TSAI production sizes; alias of shared_experts | Validated alias of shared_experts; change both in overrides. |
| 98 | `moe.first_k_dense_replace` | 0 | runtime_control | User dense-prefix ablation; zero preserves uniform MoE control | check_config.py:182,183; model.py:213 |
| 99 | `moe.router_balance_mode` | "switch_aux_loss" | runtime_control | User routing alternatives; default preserves reference | check_config.py:179; model.py:160,195,209 |
| 100 | `moe.bias_update_rate` | 0.001 | runtime_control | DeepSeek-V3 inspired selection-only controller hypothesis https://arxiv.org/abs/2412.19437 | check_config.py:180; model.py:209 |
| 101 | `moe.train_capacity_factor` | 1.25 | runtime_control | G5 optional finite capacity; inactive while dropless_moe is true | check_config.py:180; model.py:171 |
| 102 | `moe.eval_capacity_factor` | 2.0 | runtime_control | G5 optional evaluation capacity; inactive while dropless_moe is true | check_config.py:180; model.py:171 |
| 103 | `moe.dropless_moe` | true | runtime_control | User dropless reference requirement; alias must match dropless | check_config.py:184; model.py:170 |
| 104 | `moe.num_experts` | null | runtime_control | TSAI full-scale size injection 31 Oct; G6 benchmark topology is provided only in tiny override | check_config.py:52,58,215,269,270,297,298; model.py:153,154,156 |
| 105 | `moe.num_experts_per_tok` | null | runtime_control | TSAI full-scale size injection 31 Oct; G6 benchmark topology is provided only in tiny override | check_config.py:52,58,215,269,270; model.py:153; train.py:142 |
| 106 | `moe.shared_experts` | null | runtime_control | TSAI full-scale size injection 31 Oct; G6 benchmark topology is provided only in tiny override | check_config.py:59,181; model.py:156 |
| 107 | `moe.moe_intermediate_size` | null | runtime_control | TSAI size injection 31 Oct; null is deliberately reported until resolved | check_config.py:52,210; model.py:156 |
| 108 | `moe.shared_intermediate_size` | null | runtime_control | TSAI size injection 31 Oct; null is deliberately reported until resolved | check_config.py:52,210; model.py:156 |
| 109 | `moe.latent_size` | null | runtime_control | TSAI size injection 31 Oct; null is deliberately reported until resolved | check_config.py:52; model.py:152 |
| 110 | `moe.norm_topk_prob` | true | runtime_control | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | check_config.py:51,213; model.py:153 |
| 111 | `moe.routed_scaling_factor` | 1.0 | runtime_control | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | check_config.py:87,147,213; model.py:153 |
| 112 | `moe.aux_coefficient` | 0.01 | runtime_control | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | check_config.py:88,147; input_utils.py:202 |
| 113 | `moe.router_z_coefficient` | 0.001 | runtime_control | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | check_config.py:88,147; train.py:137 |
| 114 | `moe.dropless` | true | validated_contract_or_alias | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | Validated alias of dropless_moe; change both in overrides. |
| 115 | `output` | mapping | grouping | G5 master schema grouping of the sourced settings below | See runtime key/loop evidence; values may be inactive for the selected mechanism or disabled probe. |
| 116 | `output.factorized_chunk_vocab` | 2048 | runtime_control | G5 bounded byte-codec projection construction chunk | check_config.py:188; model.py:251 |
| 117 | `output.final_logit_softcapping` | 0.0 | runtime_control | G5 disabled control; positive cap is experimental | check_config.py:186; model.py:259 |
| 118 | `output.loss_chunk_tokens` | 16 | runtime_control | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | check_config.py:89,148; model.py:265,295 |
| 119 | `output.logit_z_coefficient` | 0.0001 | runtime_control | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | check_config.py:89,148; train.py:137 |
| 120 | `optimizer` | mapping | grouping | G5 master schema grouping of the sourced settings below | See runtime key/loop evidence; values may be inactive for the selected mechanism or disabled probe. |
| 121 | `optimizer.router_lr_mult` | 1.0 | runtime_control | User separate FP32 no-decay router parameter role | check_config.py:191; optimizers.py:49 |
| 122 | `optimizer.ke2_lr_mult` | 1.0 | runtime_control | User separate Kronecker parameter role | check_config.py:191; optimizers.py:50 |
| 123 | `optimizer.ke2_wd` | 0.0 | runtime_control | User independent Kronecker decay experiment | check_config.py:72,149,191; optimizers.py:51 |
| 124 | `optimizer.mup_enabled` | false | runtime_control | User requested transfer hooks; disabled until coordinate/width tests justify use | check_config.py:189; model.py:97,241,258; optimizers.py:38 |
| 125 | `optimizer.mup_base_width` | 96 | runtime_control | G5 tiny width anchor; not universal production muP base shapes | check_config.py:189; model.py:241,258; optimizers.py:38 |
| 126 | `optimizer.mup_attention_scaling` | "inverse_head_dim" | validated_contract_or_alias | muP-inspired attention control https://github.com/microsoft/mup | Only inverse_head_dim accepted; mup_enabled activates that fixed scaling rule. |
| 127 | `optimizer.mup_output_mult` | 1.0 | runtime_control | G5 explicit readout multiplier | check_config.py:190; model.py:258 |
| 128 | `optimizer.optimizer_type` | "muon_adamw_hybrid" | runtime_control | Instructor G6 clarification: Muon internal matrices; AdamW embedding/head/norm/bias; retain gains | check_config.py:73,159; optimizers.py:46; train.py:154 |
| 129 | `optimizer.adamw` | mapping | grouping | G5 master schema grouping of the sourced settings below | See runtime key/loop evidence; values may be inactive for the selected mechanism or disabled probe. |
| 130 | `optimizer.adamw.learning_rate` | 0.0003 | runtime_control | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | check_config.py:79,150; optimizers.py:11,52; train.py:154,155 |
| 131 | `optimizer.adamw.beta1` | 0.9 | runtime_control | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | check_config.py:78,151; optimizers.py:59 |
| 132 | `optimizer.adamw.beta2` | 0.999 | runtime_control | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | check_config.py:78,151; optimizers.py:59 |
| 133 | `optimizer.adamw.eps` | 1e-08 | runtime_control | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | check_config.py:75,158; optimizers.py:11,25,59 |
| 134 | `optimizer.adamw.weight_decay` | 0.01 | runtime_control | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | check_config.py:77,150; optimizers.py:11,31,51 |
| 135 | `optimizer.muon` | mapping | grouping | G5 master schema grouping of the sourced settings below | See runtime key/loop evidence; values may be inactive for the selected mechanism or disabled probe. |
| 136 | `optimizer.muon.learning_rate` | 0.002 | runtime_control | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | check_config.py:79,150; optimizers.py:11,52; train.py:154,155 |
| 137 | `optimizer.muon.momentum` | 0.95 | runtime_control | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | check_config.py:76,151; optimizers.py:11,20,21,22 |
| 138 | `optimizer.muon.nesterov` | true | runtime_control | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | check_config.py:51; optimizers.py:11,22 |
| 139 | `optimizer.muon.ns_steps` | 5 | runtime_control | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | check_config.py:76,151; optimizers.py:11,26 |
| 140 | `optimizer.muon.eps` | 1e-07 | runtime_control | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | check_config.py:75,158; optimizers.py:11,25,59 |
| 141 | `optimizer.muon.weight_decay` | 0.0 | runtime_control | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | check_config.py:77,150; optimizers.py:11,31,51 |
| 142 | `optimizer.embedding_weight_decay` | 0.0 | validated_contract_or_alias | Session 15 V5 decisions; current user specification | Validated alias of ke2_wd; change both in overrides. |
| 143 | `training` | mapping | grouping | G5 master schema grouping of the sourced settings below | See runtime key/loop evidence; values may be inactive for the selected mechanism or disabled probe. |
| 144 | `training.seed` | 1234 | runtime_control | Instructor 31 Oct empty-diff gate, seed 1234 | check_config.py:143,306; model.py:365; train.py:32 |
| 145 | `training.steps` | 30 | runtime_control | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | check_config.py:52,90,142,143,193; optimizers.py:69,71; input_utils.py:203,217; train.py:122,160,183 |
| 146 | `training.sequence_length` | null | runtime_control | TSAI size injection 31 Oct; null is deliberately reported until resolved | check_config.py:52,111,279; input_utils.py:202; train.py:64 |
| 147 | `training.batch_size` | 2 | runtime_control | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | check_config.py:52,142; train.py:64 |
| 148 | `training.gradient_clip` | 1.0 | runtime_control | Session 15 V5 decisions; current user specification | check_config.py:90,143; train.py:145,154 |
| 149 | `training.warmup_steps` | 3 | runtime_control | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | check_config.py:90,143,193,343,344; optimizers.py:66; monitoring.py:15 |
| 150 | `training.flush_every` | 10 | runtime_control | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | check_config.py:91,142; train.py:178 |
| 151 | `data` | mapping | grouping | G5 master schema grouping of the sourced settings below | See runtime key/loop evidence; values may be inactive for the selected mechanism or disabled probe. |
| 152 | `data.dataset_path` | "fixture" | runtime_control | G5 portable default; --data-path overrides without hardcoded domains | train.py:52 |
| 153 | `data.validation_dataset_path` | "auto_split" | runtime_control | G5 document-hash split unless explicit held-out path provided | train.py:52 |
| 154 | `data.slice_documents` | 64 | runtime_control | G5 bounded deterministic quick-verification slice; full mode uses every document | check_config.py:123,332; train.py:52 |
| 155 | `data.mode` | "deterministic_slice" | runtime_control | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | check_config.py:93,332; train.py:59,61,67 |
| 156 | `data.bpb_denominator` | "exact_scored_token_bytes" | validated_contract_or_alias | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | Fixed exact_scored_token_bytes accounting, enforced. |
| 157 | `data.document_attention` | "isolated" | validated_contract_or_alias | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | Fixed isolated document windows, enforced. |
| 158 | `data.loss_normalization` | "valid_tokens" | validated_contract_or_alias | G5-Week1-reference-baseline (26 Oct); provisional local control, not a TSAI-approved production choice | Fixed valid_tokens summed objective, enforced. |
| 162 | `distributed` | mapping | grouping | G5 master schema grouping of the sourced settings below | See runtime key/loop evidence; values may be inactive for the selected mechanism or disabled probe. |
| 163 | `distributed.dp_size` | null | validated_contract_or_alias | G7 production data-parallel topology pending | Distributed contract/guard only; CLI runtime rejects nontrivial topology or ZeRO-3. No collectives or sharding. |
| 164 | `distributed.ep_size` | null | validated_contract_or_alias | G7 production expert-parallel topology pending | Distributed contract/guard only; CLI runtime rejects nontrivial topology or ZeRO-3. No collectives or sharding. |
| 165 | `distributed.tp_size` | null | validated_contract_or_alias | G7 production tensor-parallel topology pending | Distributed contract/guard only; CLI runtime rejects nontrivial topology or ZeRO-3. No collectives or sharding. |
| 166 | `distributed.cp_size` | null | validated_contract_or_alias | G7 production context-parallel topology pending | Distributed contract/guard only; CLI runtime rejects nontrivial topology or ZeRO-3. No collectives or sharding. |
| 167 | `distributed.activation_checkpointing` | false | runtime_control | G5 selective expert-FFN rematerialization control; no controller side effects | check_config.py:235; model.py:156,395 |
| 168 | `distributed.zero_stage` | 0 | validated_contract_or_alias | G5-Week1-single-process-baseline; categorical policy, not an open size; stage 3 requires G6/G7 integration | Distributed contract/guard only; CLI runtime rejects nontrivial topology or ZeRO-3. No collectives or sharding. |
| 169 | `distributed.moe_sharding_strategy` | "expert_data_parallel" | validated_contract_or_alias | Current user requested distributed architecture contract | Distributed contract/guard only; CLI runtime rejects nontrivial topology or ZeRO-3. No collectives or sharding. |
| 170 | `distributed.zero3_shard_dense_params` | true | validated_contract_or_alias | Current user ZeRO-3 dense parameter contract | Distributed contract/guard only; CLI runtime rejects nontrivial topology or ZeRO-3. No collectives or sharding. |
| 171 | `distributed.keep_router_in_fp32_under_zero` | true | validated_contract_or_alias | Current user stability requirement; router scores remain FP32 | Distributed contract/guard only; CLI runtime rejects nontrivial topology or ZeRO-3. No collectives or sharding. |
| 172 | `distributed.stage3_param_persistence_threshold` | null | validated_contract_or_alias | G5/G7 production size and memory tuning pending | Distributed contract/guard only; CLI runtime rejects nontrivial topology or ZeRO-3. No collectives or sharding. |
| 173 | `distributed.reduce_bucket_size_elements` | null | validated_contract_or_alias | G5/G7 production size and memory tuning pending; unit elements | Distributed contract/guard only; CLI runtime rejects nontrivial topology or ZeRO-3. No collectives or sharding. |
| 174 | `distributed.stage3_prefetch_bucket_size_elements` | null | validated_contract_or_alias | G5/G7 production size and memory tuning pending; unit elements | Distributed contract/guard only; CLI runtime rejects nontrivial topology or ZeRO-3. No collectives or sharding. |
| 175 | `distributed.overlap_comm` | false | validated_contract_or_alias | G5 deterministic reference default; measure overlap separately | Distributed contract/guard only; CLI runtime rejects nontrivial topology or ZeRO-3. No collectives or sharding. |
| 176 | `data_curriculum` | mapping | grouping | G5 master schema grouping of the sourced settings below | See runtime key/loop evidence; values may be inactive for the selected mechanism or disabled probe. |
| 177 | `data_curriculum.packing_mode` | "document_isolated" | validated_contract_or_alias | G5 implemented byte-accounted document-isolated windows | Only document_isolated supported; no general bin packing. |
| 178 | `data_curriculum.fim_rate` | 0.0 | validated_contract_or_alias | G5 disabled FIM until tokenizer marker/data contract is supplied; positive rates explicitly rejected | Only zero accepted; FIM markers/transforms unimplemented. |
| 179 | `data_curriculum.stage_rng_seed_stride` | 1000 | runtime_control | G5 private sampler seed offset per curriculum stage | check_config.py:238; train.py:97,128 |
| 180 | `data_curriculum.global_tokens_per_step` | null | runtime_control | TSAI/G5 token budget pending; counts VALID target tokens, not padded slots | check_config.py:135; train.py:134 |
| 181 | `data_curriculum.enforce_token_batch_invariance` | true | validated_contract_or_alias | User constant valid tokens per optimizer update | Must be true; runtime trims final targets to exact VALID-token budget. |
| 182 | `data_curriculum.transition_ramp_steps` | 2 | runtime_control | G5 short reference interpolation; production duration requires measurement | check_config.py:137; input_utils.py:218 |
| 183 | `data_curriculum.transition_curve` | "cosine" | runtime_control | User smooth cosine/linear transition requirement | check_config.py:137; input_utils.py:219 |
| 184 | `data_curriculum.reset_position_ids_on_eos` | true | validated_contract_or_alias | User boundary hygiene; document-isolated batching is stronger than packed leakage control | Must be true; boundary_metadata always resets positions. |
| 185 | `data_curriculum.intra_document_causal_mask` | true | validated_contract_or_alias | User no cross-document attention requirement | Must be true; document equality mask always active. |
| 186 | `data_curriculum.weighting_mode` | "static" | runtime_control | User static vs online_excess_loss hook; not a full DoReMi reproduction | check_config.py:139,313; input_utils.py:225,233; train.py:169 |
| 187 | `data_curriculum.min_domain_weight` | 0.05 | runtime_control | G5 floor prevents configured slice starvation | check_config.py:166; input_utils.py:226 |
| 188 | `data_curriculum.online_weight_lr` | 0.1 | runtime_control | G5 exponentiated excess-loss update hypothesis | check_config.py:167; input_utils.py:236 |
| 189 | `data_curriculum.domain_labels` | ["slice_0"] | runtime_control | G5 arbitrary replaceable slice IDs; no semantic domains required | check_config.py:165; input_utils.py:234; train.py:51 |
| 190 | `data_curriculum.reference_losses` | [0.0] | runtime_control | G5 explicit per-slice reference; online mode requires meaningful calibrated baselines | check_config.py:167,313; train.py:175 |
| 191 | `data_curriculum.enabled` | true | runtime_control | Current user requested domain-agnostic three-stage curriculum | check_config.py:105,114,118,122,281,283,330,342; model.py:230,313,350,365; input_utils.py:202,216; train.py:68,75,76,132; monitoring.py:14 |
| 192 | `data_curriculum.stage_1_warmup` | mapping | grouping | G5 master schema grouping of the sourced settings below | See runtime key/loop evidence; values may be inactive for the selected mechanism or disabled probe. |
| 193 | `data_curriculum.stage_1_warmup.mixture_weights` | [1.0] | runtime_control | G5 one-slice control; order matches data_curriculum.domain_labels | check_config.py:177; input_utils.py:223,224,225,226,227,236; train.py:136,154 |
| 194 | `data_curriculum.stage_1_warmup.router_temperature` | 1.0 | runtime_control | G5 unbiased softmax temperature control | check_config.py:178; input_utils.py:221,224; train.py:75,131,154 |
| 195 | `data_curriculum.stage_1_warmup.step_fraction` | 0.1 | runtime_control | G5 provisional schedule, not TSAI-approved recipe | check_config.py:107,170,175,193; optimizers.py:69; input_utils.py:205,217 |
| 196 | `data_curriculum.stage_1_warmup.seq_len` | null | runtime_control | TSAI production sizes due 31 Oct | check_config.py:109,171,276; train.py:97,128,154 |
| 197 | `data_curriculum.stage_1_warmup.rope_theta` | 10000.0 | runtime_control | G5 schedule hypothesis; must be validated on fixed evaluation contexts | check_config.py:85,109,145,170,172; model.py:26; input_utils.py:202; train.py:76,129,154 |
| 198 | `data_curriculum.stage_1_warmup.moe_aux_loss_coeff` | 0.03 | runtime_control | G5 initial routing-balancing hypothesis | check_config.py:109,170,173; input_utils.py:221; train.py:137,154 |
| 199 | `data_curriculum.stage_2_main` | mapping | grouping | G5 master schema grouping of the sourced settings below | See runtime key/loop evidence; values may be inactive for the selected mechanism or disabled probe. |
| 200 | `data_curriculum.stage_2_main.mixture_weights` | [1.0] | runtime_control | G5 one-slice control; order matches data_curriculum.domain_labels | check_config.py:177; input_utils.py:223,224,225,226,227,236; train.py:136,154 |
| 201 | `data_curriculum.stage_2_main.router_temperature` | 1.0 | runtime_control | G5 unbiased softmax temperature control | check_config.py:178; input_utils.py:221,224; train.py:75,131,154 |
| 202 | `data_curriculum.stage_2_main.step_fraction` | 0.7 | runtime_control | G5 provisional schedule | check_config.py:107,170,175,193; optimizers.py:69; input_utils.py:205,217 |
| 203 | `data_curriculum.stage_2_main.seq_len` | null | runtime_control | TSAI production sizes due 31 Oct | check_config.py:109,171,276; train.py:97,128,154 |
| 204 | `data_curriculum.stage_2_main.rope_theta` | 100000.0 | runtime_control | G5 schedule hypothesis | check_config.py:85,109,145,170,172; model.py:26; input_utils.py:202; train.py:76,129,154 |
| 205 | `data_curriculum.stage_2_main.moe_aux_loss_coeff` | 0.01 | runtime_control | G5 main-stage balancing hypothesis | check_config.py:109,170,173; input_utils.py:221; train.py:137,154 |
| 206 | `data_curriculum.stage_3_anneal` | mapping | grouping | G5 master schema grouping of the sourced settings below | See runtime key/loop evidence; values may be inactive for the selected mechanism or disabled probe. |
| 207 | `data_curriculum.stage_3_anneal.mixture_weights` | [1.0] | runtime_control | G5 one-slice control; order matches data_curriculum.domain_labels | check_config.py:177; input_utils.py:223,224,225,226,227,236; train.py:136,154 |
| 208 | `data_curriculum.stage_3_anneal.router_temperature` | 1.0 | runtime_control | G5 unbiased softmax temperature control | check_config.py:178; input_utils.py:221,224; train.py:75,131,154 |
| 209 | `data_curriculum.stage_3_anneal.step_fraction` | 0.2 | runtime_control | G5 provisional schedule | check_config.py:107,170,175,193; optimizers.py:69; input_utils.py:205,217 |
| 210 | `data_curriculum.stage_3_anneal.seq_len` | null | runtime_control | TSAI production sizes due 31 Oct | check_config.py:109,171,276; train.py:97,128,154 |
| 211 | `data_curriculum.stage_3_anneal.rope_theta` | 1000000.0 | runtime_control | G5 schedule hypothesis; high theta is not proof of long-context capability | check_config.py:85,109,145,170,172; model.py:26; input_utils.py:202; train.py:76,129,154 |
| 212 | `data_curriculum.stage_3_anneal.moe_aux_loss_coeff` | 0.001 | runtime_control | G5 annealed balancing hypothesis | check_config.py:109,170,173; input_utils.py:221; train.py:137,154 |
| 213 | `explainability` | mapping | grouping | G5 master schema grouping of the sourced settings below | See runtime key/loop evidence; values may be inactive for the selected mechanism or disabled probe. |
| 214 | `explainability.enabled` | true | runtime_control | Current user native XAI contract | check_config.py:105,114,118,122,281,283,330,342; model.py:230,313,350,365; input_utils.py:202,216; train.py:68,75,76,132; monitoring.py:14 |
| 215 | `explainability.track_perplexity_and_bpb` | true | validated_contract_or_alias | Current user first-class exact CE-derived metrics requirement | Must be true; mandatory metric policy, not a disable switch. |
| 216 | `explainability.track_residual_cosine_sim` | true | runtime_control | Current user residual input-output diagnostic | check_config.py:114; model.py:304 |
| 217 | `explainability.track_attention_entropy` | true | runtime_control | Current user per-head Shannon entropy diagnostic | check_config.py:114; model.py:305 |
| 218 | `explainability.track_moe_router_metrics` | true | runtime_control | Current user expert utilization and router stability diagnostics | check_config.py:114; model.py:306 |
| 219 | `explainability.enable_logit_lens` | true | runtime_control | Current user intermediate final-norm/head readout requirement | check_config.py:114; train.py:132 |
| 220 | `explainability.sae_tap_points` | ["resid_mid", "mlp_out", "moe_router_logits"] | runtime_control | Current user native detached activation interface | check_config.py:117,325; model.py:350 |
| 221 | `explainability.logit_lens_every_steps` | 10 | runtime_control | G5 independent lens overhead cadence | check_config.py:92,323; train.py:132 |
| 222 | `explainability.tap_every_steps` | 10 | runtime_control | G5 overhead-limited native hook cadence | check_config.py:116,323; train.py:132 |
| 223 | `explainability.sae_probe` | mapping | grouping | G5 master schema grouping of the sourced settings below | See runtime key/loop evidence; values may be inactive for the selected mechanism or disabled probe. |
| 224 | `explainability.sae_probe.enabled` | false | runtime_control | G5 no invented trained SAE; probe must be deliberately enabled | check_config.py:105,114,118,122,281,283,330,342; model.py:230,313,350,365; input_utils.py:202,216; train.py:68,75,76,132; monitoring.py:14 |
| 225 | `explainability.sae_probe.kind` | "random_topk_reference" | runtime_control | G5 optional untrained diagnostic baseline, not learned interpretable features | check_config.py:119,122,327,330; model.py:365; train.py:68 |
| 226 | `explainability.sae_probe.weights_path` | "none" | runtime_control | G5 optional trained Top-K SAE checkpoint; none means no external artifact | check_config.py:122,331; model.py:365; train.py:68 |
| 227 | `explainability.sae_probe.seed` | 1729 | runtime_control | G5 isolated Top-K reference probe RNG; effective seed adds tap width | check_config.py:143,306; model.py:365; train.py:32 |
| 228 | `explainability.sae_probe.feature_count` | 64 | runtime_control | G5 low-cost reference probe width | check_config.py:120,328; model.py:365 |
| 229 | `explainability.sae_probe.top_k` | 8 | runtime_control | G5 optional sparse reconstruction diagnostic | check_config.py:52,120,328; model.py:365 |
| 230 | `explainability.sae_probe.dead_feature_window` | 100 | runtime_control | G5 provisional per-tap observation window, not training-step count | check_config.py:121,329; model.py:369,372 |
| 231 | `explainability.sae_probe.dead_feature_fraction_threshold` | 0.95 | runtime_control | G5 provisional alarm bar requiring calibration | check_config.py:121,329; model.py:372 |
| 233 | `embeddings_ke2` | mapping | grouping | G5 master schema grouping of the sourced settings below | See runtime key/loop evidence; values may be inactive for the selected mechanism or disabled probe. |
| 234 | `embeddings_ke2.lm_head_mode` | "untied_dense" | runtime_control | G5 supported untied dense, dynamically tied KE lookup and chunked factorized KE head; correctness paths | check_config.py:231; model.py:238,251 |
| 235 | `embeddings_ke2.mtp_num_heads` | 0 | runtime_control | G5 optional direct future-token auxiliary transforms with shared final vocabulary readout | check_config.py:232; model.py:238 |
| 236 | `embeddings_ke2.mtp_loss_weight` | 0.1 | runtime_control | G5 experimental auxiliary coefficient; inactive at zero heads | check_config.py:232; train.py:137 |
| 237 | `scheduler` | mapping | grouping | G5 master schema grouping of the sourced settings below | See runtime key/loop evidence; values may be inactive for the selected mechanism or disabled probe. |
| 238 | `scheduler.type` | "wsd" | runtime_control | User WSD requirement, coupled to curriculum stage fractions | check_config.py:68,86,146,159,192,193,229; model.py:51,152; optimizers.py:67; input_utils.py:11 |
| 239 | `scheduler.min_lr_ratio` | 0.1 | runtime_control | G5 floor hypothesis | check_config.py:192; optimizers.py:73 |
| 240 | `scheduler.decay_style` | "cosine" | runtime_control | G5 supported cosine/sqrt_1_minus_t annealing | check_config.py:192; optimizers.py:72 |
| 241 | `precision` | mapping | grouping | G5 master schema grouping of the sourced settings below | See runtime key/loop evidence; values may be inactive for the selected mechanism or disabled probe. |
| 242 | `precision.param_dtype` | "float32" | validated_contract_or_alias | G5 deterministic reference only; lower precision requires separate implementation/verification | Fixed float32 capability enforced by validator; no dtype conversion runtime. |
| 243 | `precision.compute_dtype` | "float32" | validated_contract_or_alias | G5 deterministic reference | Fixed float32 capability enforced by validator; no dtype conversion runtime. |
| 244 | `precision.grad_reduce_dtype` | "float32" | validated_contract_or_alias | G5 distributed precision contract, no distributed runtime claimed | Fixed float32 capability enforced by validator; no dtype conversion runtime. |
| 245 | `precision.router_dtype` | "float32" | validated_contract_or_alias | Instructor/user router stability contract | Fixed float32 capability enforced by validator; no dtype conversion runtime. |
| 246 | `precision.loss_dtype` | "float32" | validated_contract_or_alias | User FP32 logits/loss requirement | Fixed float32 capability enforced by validator; no dtype conversion runtime. |
| 247 | `precision.allow_tf32` | false | runtime_control | G5 exact same-environment reference | check_config.py:239; train.py:44 |
| 248 | `checkpointing` | mapping | grouping | G5 master schema grouping of the sourced settings below | See runtime key/loop evidence; values may be inactive for the selected mechanism or disabled probe. |
| 249 | `checkpointing.save_every_steps` | 0 | runtime_control | G5 periodic saves disabled by default; stop-after still saves | check_config.py:194,240; train.py:180 |
| 250 | `checkpointing.keep_last_n` | 1 | runtime_control | G5 checkpoint retention default | check_config.py:240; train.py:118 |
| 251 | `checkpointing.save_optimizer_state` | true | runtime_control | User exact resume contract | check_config.py:241; train.py:107,108 |
| 252 | `checkpointing.save_rng_and_dataloader_state` | true | runtime_control | User exact resume contract | check_config.py:241; train.py:107,109 |
| 253 | `evaluation` | mapping | grouping | G5 master schema grouping of the sourced settings below | See runtime key/loop evidence; values may be inactive for the selected mechanism or disabled probe. |
| 254 | `evaluation.eval_every_steps` | 5 | runtime_control | G5 held-out cadence; tiny overrides to every update | check_config.py:242; train.py:160 |
| 255 | `evaluation.eval_batches` | 32 | runtime_control | G5 fixed capped held-out/probe sample | check_config.py:242; train.py:64 |
| 256 | `evaluation.exclude_aux_loss_from_val` | true | validated_contract_or_alias | User CE-only PPL/BPB validation contract | Must be true; validation always CE-only. |
| 257 | `evaluation.compute_token_ppl` | true | validated_contract_or_alias | User required first-class token perplexity | Must be true; mandatory PPL output. |
| 258 | `evaluation.compute_bpb` | true | validated_contract_or_alias | User exact text-byte accounting contract | Must be true; mandatory exact byte accounting. |
| 260 | `monitoring` | mapping | grouping | G5 master schema grouping of the sourced settings below | See runtime key/loop evidence; values may be inactive for the selected mechanism or disabled probe. |
| 261 | `monitoring.enabled` | true | runtime_control | Revant Gupta train.py monitoring concept at 9aa4fcf; deterministic master implementation | check_config.py:105,114,118,122,281,283,330,342; model.py:230,313,350,365; input_utils.py:202,216; train.py:68,75,76,132; monitoring.py:14 |
| 262 | `monitoring.history_window` | 100 | runtime_control | G5 tiny-reference monitoring window, provisional and not a calibrated production threshold | check_config.py:343,344; monitoring.py:33 |
| 263 | `monitoring.warmup_steps` | 10 | runtime_control | Revant Gupta EMA_WARMUP prevents early zero-variance z-score artifacts | check_config.py:90,143,193,343,344; optimizers.py:66; monitoring.py:15 |
| 264 | `monitoring.spike_sigma` | 7.0 | runtime_control | Revant Gupta safety.spike_sigma; warning threshold requires G8 calibration | check_config.py:345; monitoring.py:29 |
| 265 | `monitoring.ema_alpha` | 0.97 | runtime_control | Revant Gupta safety.ema_alpha reference hypothesis | check_config.py:345; monitoring.py:21 |
| 266 | `monitoring.ema_z_threshold` | 2.5 | runtime_control | Revant Gupta reference threshold, reported as warning after warmup only | check_config.py:345; monitoring.py:30 |
| 267 | `monitoring.max_attn_logit` | 100.0 | runtime_control | Revant Gupta plan stability diagnostic, provisional magnitude bar | check_config.py:345; monitoring.py:31 |
| 268 | `monitoring.max_load_violation` | 1.0 | runtime_control | Revant Gupta MaxVio diagnostic; evaluated with patience rather than single-step failure | check_config.py:345; monitoring.py:26 |
| 269 | `monitoring.imbalance_patience` | 100 | runtime_control | G5 short-run sustained-imbalance warning window; G8 to calibrate | check_config.py:343; monitoring.py:32 |
