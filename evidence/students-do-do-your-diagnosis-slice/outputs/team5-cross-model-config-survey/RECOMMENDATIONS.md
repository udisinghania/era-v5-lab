# Cross-model config survey: common core and useful experimental options

Survey requested25Oct2026 and completed across the local date boundary26Oct. This is a curated sample, not a statistical claim about all open-weight models. Complete snapshots, returned Hub revisions, SHA256 fingerprints and retrieval times are in manifest.json. Seven original models plus six additions were parsed. Added Qwen3.8-Flash-Next, Qwen3.8-27B, GPT-OSS20B, Gemma4-26B-A4B, Gemma4-31B and Mistral Small4. Llama4 Scout's requested config returned401 and is excluded. No gated access was bypassed. The HF connector was unavailable; public configs were downloaded directly.

13 configs,11MoE and2dense. Sibling models share designs, so raw frequency is descriptive only. Normalize nested text_config and field aliases; do not treat generation top_k as expert selection, a vision config as language config, or an absent field as an absent feature.

## Common declarations we should retain

| Declaration in this sample | Observed | Our interpretation |
| --- | --- | --- |
|Vocabulary size, hidden width, query heads, KV heads, norm epsilon |13/13 |Core structural fields; choose values from our own budget/contract. |
|Explicit layer-count number |12/13 |Nemotron instead exposes a108-entry component schedule; depth needs a declared counting convention. |
|Explicit mixer/layer schedule in surveyed aliases |10/13 |Make per-layer layouts possible even if the initial model repeats one block. |
|Input/output tying flag |13/13:10false,3true |Keep explicit; our Kronecker projection cannot directly use conventional table tying. |
|Attention dropout |11explicit; all11zero |Zero is a defensible deterministic control; two undeclared do not prove anything about defaults. |
|Attention bias |10false,1true,2undeclared |False is common, not universal; GPT-OSS is the explicit true case. |
|Checkpoint dtype |12explicit:11BF16,1FP32 |Separate checkpoint representation from training compute/state precision. |
|use_cache |13true |Inference setting, not an instruction to retain an autoregressive KV cache in our full-sequence training loop. |
|Expert count and experts/token |Explicit positive counts for all11MoE cases |Canonical names avoid num_local_experts/n_routed_experts/top_k_experts alias confusion. |
|Selected-expert normalization |8explicit:7true,1false |Must be a separate routing choice; not implied by top-k. |

Norm-epsilon fields suggest normalization conventions but do not by themselves prove the norm used in every submodule. SiLU is explicitly declared in8 configs; Gemma uses GELU, Kimi declares SiTU, Nemotron declares ReLU2, and LFM leaves the activation to implementation defaults. Do not claim universal SwiGLU from names alone.

Canonical core fields: model_type/schema version; tokenizer identity/hash and special IDs; vocab_size; hidden_size; layer count AND schedule; norm kind/epsilon/gain/placement; attention head geometry/bias/dropout; positional policy; dense/expert FFN widths and activation; routing topology/score/normalization/scale; head kind/tying; separate checkpoint, training and generation sections. Our source/default/provenance fields remain an additional requirement even when public configs omit them.

For the EXISTING control, retain Brahmic131072 pinned artifact, Kronecker-only dynamic exact-byte input, RMSNorm gains/pre-norm, GQA+RoPE reference, zero attention dropout, explicit bias-free reference, untied full-vocabulary head and exact chunked CE. These are our controlled choices and course/user constraints, not values voted into correctness by13JSONfiles. Final dimensions remain TSAI-open.

## Useful less-common choices, ranked for us

| Idea | Source evidence | Proposed config fields | Priority and limits |
| --- | --- | --- | --- |
|Selected-weight renormalization and routed scaling |OLMoE false versus LFM/MiMo/DeepSeek/GLM/Nemotron/Mistral true; routed scales vary |router.normalize_selected_weights,router.output_scale |HIGH:small isolated calculation, independent output/gradient tests; keep score transform separate. |
|Shared expert gets its own intermediate width |Nemotron routed5120/shared10240; Qwen separate shared_expert_intermediate_size |moe.routed_intermediate_size,moe.shared_intermediate_size |HIGH:our current model reuses one expert width; useful budget knob without changing tokenizer. |
|Dense-prefix versus MoE layers |Kimi first_k_dense_replace1,GLM3,LFMnum_dense_layers2 |model.mlp_layer_types or moe.dense_prefix_layers |HIGH:can test first layer dense versus routed; parameter/active compute budgets must be reported. |
|Latent width plus latent normalization |Nemotron moe_latent_size;Kimi routed_expert_hidden_size and latent_moe_use_norm |moe.latent_dim,moe.latent_norm.kind/placement/epsilon |HIGH:we already have latent path, but no latent norm. Field name alone does not establish exact normalization location; inspect model code. |
|Independent Q/K/V and local/global attention geometry |MiMo,DeepSeek,GLM,Gemma,Qwen,Mistral |attention.qk_head_dim,value_head_dim,num_kv_heads,local/global subconfigs |HIGH schema value; implementation effort varies. hidden_size/num_heads is not universal, although valid in our current reference. |
|Partial RoPE and different local/global bases |Gemma separate full/sliding rope policies;MiMo partial and local settings;Qwen partial |position.partial_rotary_factor,position.by_layer_type |MEDIUM:good follow-up at meaningful context; fractional rotary dimension requires valid rounding/even-width contract. |
|Expert activation bounds |GPT-OSS swiglu_limit7;DeepSeek/GLM10 |experts.activation_limit and exact limit_stage/function |MEDIUM stability ablation. Read source calculation before implementing; not generic output clamping. |
|Final-logit soft cap |Both Gemma configs final_logit_softcapping30 |output.logit_softcap |MEDIUM:compare separately with course output z-loss; don't enable every stabilization method together. Full vocabulary can remain exact despite modified logits. |
|Hybrid mixer schedule |LFMconv/full;Qwenlinear/full;Gemma andGPT-OSSlocal/full;GLMlinear/sparse;NemotronMamba/MoE/attention |model.layer_types plus backend-specific configs |MEDIUM/LATER: important for final long context, but a new kernel/recurrent-state family is not a cheap boolean. |
|MTP predictor topology and sharing |Positive count fields in6files;Kimiexplicit0;others not declared by our aliases |mtp.enabled,predictor_count,block_types,share_head,loss_coefficient |Course-priority design item, not universally present. Implement after core head/KE contracts; source count fields do not specify entire training algorithm. |
|Attention output gates |QwenFlash output_gate_typesigmoid;denseQwen swish |attention.output_gate |Already partly supported in our sigmoid prototype; different gate parameterization needs independent checks. |
|K/V-sharing variants |Gemma attention_k_eq_v=true,plusnum_global_key_value_heads |attention.kv_sharing_policy |LATER:verify exact model-code semantics and kernel support before assuming memory savings. |
|Learned residual mixing |Qwenhc_count/hc_lowrank;DeepSeek/GLMhc_*;Kimiattn_res_block_size |residual.kind and method-specific settings |LATER:distinct mechanisms, not synonyms for midpoint; avoid combining with reversibility without a separate derivation/test. |

Do not infer absence from omission. Positive MTP count is evidence of a declaration, not a proof of the exact predictor depth or generation algorithm. num_kv_shared_layers0 in Gemma also means not every sharing-looking field is enabled. Implementation-aware conditions are essential.

## What we should leave out of the current experiment

- Learned N-gram/Engram input lookup tables from Qwen/DeepSeek: conflict with the current Kronecker-only input scope unless the user deliberately changes that scope.
- Multimodal encoders and their token IDs: outside our language-only pilot.
- Checkpoint quantization copied as training precision: six artifacts declare quantization; this is not a recipe for from-scratchFP8/FP4 training on our GPUs.
- mHC/gated/attention residuals added as if they were midpoint: they are different equations and memory/gradient behavior.
- Million-token context values copied into a config: do not provide memory, trained positional behavior or kernels.
- Foreign vocabulary IDs: equal vocabulary size in Nemotron/Mistral does not mean our Brahmic token mapping.

## Recommended immediate experiment selection

First finish course-aligned QK-norm, output z-loss, role-specific optimizer/decay and routing metrics from the previous review. Cross-model statistics do not override Session15 or the instructor's Muon/AdamW allocation.

Then prioritize four focused architectural controls: (1) selected-weight normalization, (2) routed/shared FFN widths separately, (3) zero/one dense-prefix layer, (4) latent normalization after source-code confirmation. Each should have a matched control and a precise parameter/compute account. Defer large hybrid kernels, novel residuals and low-bit training.

A compact future schema might expose input/attention/mlp/router/output/residual plus training/precision/inference namespaces. All selected options must be implemented and validated; unknown options must fail. Distinguish supported defaults from proposed/open decisions. Do not grow the runnable config into a list of nonfunctional flags.

## Evidence files

manifest.json records original repos/revisions/fingerprints and failed retrieval. configs/ contains complete downloaded files. field_mapping.json records EXACT observed field paths and values; frequency.json contains reproducible counts. This is a review only: no training, changes to old configs, or automatic adoption of a reference value.
