import collections,hashlib,json,pathlib
B=pathlib.Path.cwd();R=B/'outputs/team5-v5-decision-review';V2=B/'outputs/team5-config-playground-v2'
manifest=json.loads((R/'reference_manifest.json').read_text());sources=json.loads((V2/'configs/config.json').read_text())['_sources']
for n,pages in {8:[60,61,62,63],9:[58],10:[37,38],11:[36],12:[28,29],13:[58,59,60,61,63,64,65],14:[51,52]}.items():sources[f'S{n}']['pdf_pages']=pages;sources[f'S{n}'].pop('pages',None)
for name,m in manifest.items():sources['REF_'+name.upper()]={'authority':'Published checkpoint config; field inspiration, NOT V5 requirements or training recipe','reference':f"https://huggingface.co/{m['repo']}/blob/{m['commit']}/config.json",'sha256':m['sha256'],'snapshot_file':f'reference_configs/{name}.json','revision':m['commit']}
sources['MIDPOINT_PAPER']={'authority':'Primary paper identified from Session13','reference':'https://arxiv.org/abs/2512.02056','note':'Source located; implementation variant not yet selected.'}
sources['CURRENT_INSTRUCTOR']={'authority':'Newest task supplied by user','reference':'This chat, 25 Oct 2026: keep size values open until TSAI supplies them 31 Oct; no inherited V4 recipes; YAML remains required submission.'}
c={'_meta':{'kind':'DESIGN_PROPOSAL_NOT_TRAINING_INPUT','schema_version':3,'execution_allowed':False,'as_of':'2026-10-25','purpose':'Record course decisions, sourced hypotheses and open contracts without mutating any completed run.'},'_sources':sources}
def field(v,ids,reason,status='open',implementation='contract_only',options=None):
 d=dict(default=v,source=dict(ids=ids.split(),reason=reason),decision_status=status,implementation=implementation)
 if options is not None:d['options']=options
 return d
def add(section,key,v,ids,reason,status='open',implementation='contract_only',options=None):
 obj=c
 for part in section.split('.'):obj=obj.setdefault(part,{})
 obj[key]=field(v,ids,reason,status,implementation,options)
# Hard constraints and exact local artifact identities.
for k,v in [('identifier','theschoolofai/BrahmicTokenizer-131K'),('vocab_size',131072),('sha256','01d968a7970b029c071b29f060abf6104b66168dedf2ff3b1a0290a545739fff'),('eos_token_id',36),('pad_token_id',130726)]:add('tokenizer',k,v,'USER TOKENIZER','Current pinned reference artifact; keep production G3 confirmation distinct.','confirmed_constraint','supported_v2')
for k,v in [('kind','kronecker_only'),('reference_version','KE_v1'),('mode','dynamic'),('byte_mapping','exact_bytelevel'),('reference_pos_dim',32)]:add('embedding',k,v,'USER KE TEAM5','Reference control; actual G4 KE2 interface remains a separate contract.','confirmed_constraint' if k=='kind' else 'prototype_default','supported_v2')
add('embedding','ke2_output_shape',None,'CURRENT_INSTRUCTOR','Await G4 shape contract; do not derive it from KE v1.')
for k in ['hidden_size','num_hidden_layers','total_parameter_target','active_parameter_target']:add('model',k,None,'CURRENT_INSTRUCTOR S8 S13 S14','Newest task leaves production sizes open. Session13 96-layer statement is recorded as conflicting older context, not adopted.')
for k in ['layer_types','mlp_layer_types']:add('model',k,None,'S8 REF_LFM REF_GLM REF_NEMOTRON','Make mixer/FFN schedule explicit; source-specific indexing/count conventions must be normalized.','open','not_implemented')
for k in ['num_attention_heads','num_key_value_heads','head_dim','value_head_dim']:add('attention',k,None,'S8 REF_MIMO REF_DEEPSEEK','Final geometry depends on chosen width AND attention implementation, not a universal width/heads identity.','open','partially_supported')
add('attention','kind',None,'S8 REF_LFM REF_GLM REF_DEEPSEEK','GQA reference alone is not a long-context solution.','open','partially_supported',['causal_gqa','sliding_window_hybrid','linear_attention_hybrid','compressed_sparse_attention'])
add('attention','gate','headwise_sigmoid','GATE TEAM5','Supported proxy option, not mandated by G6 acceptance.','prototype_default','supported_v2',['none','headwise_sigmoid'])
add('attention','bias',False,'TEAM5 REF_OLMOE','Reference choice; not a universal instruction.','prototype_default','supported_v2')
add('attention','dropout',0.0,'S10 S13 TEAM5','Current reconstruction has no RNG replay, so zero dropout is required by this implementation.','prototype_default','supported_v2')
for k in ['sliding_window','sparse_top_k','compression_ratio_by_layer','kv_source_layers','cross_chunk_state']:add('attention',k,None,'S8 REF_MIMO REF_DEEPSEEK','Long-context candidates need explicit parameters and measured target-length comparison.','open','not_implemented')
add('position','kind','rope','S8 TEAM5','Current reference; stored learned absolute tables are ruled out by the course direction.','prototype_default','supported_v2')
for k in ['rope_theta','partial_rotary_factor','extension_method','extension_factor','native_training_context','target_context']:add('position',k,None,'S8 REF_LFM REF_MIMO REF_DEEPSEEK','Separate affordable training context from intended serving context; no inherited extension ratio.','open','partially_supported' if k=='rope_theta' else 'not_implemented')
add('normalization','placement','pre_norm','G6_INSTRUCTOR','Pre-LN specifies placement, not norm family.','benchmark_direction','supported_v2')
add('normalization','kind',None,'G6_INSTRUCTOR REF_OLMOE','Choose RMSNorm/LayerNorm explicitly; current control implements RMSNorm only.','open','partially_supported',['rmsnorm','layernorm'])
add('normalization','gain',True,'G6_INSTRUCTOR','Retain trainable gains.','confirmed_constraint','supported_v2')
add('normalization','epsilon',None,'REF_OLMOE REF_DEEPSEEK TEAM5','Checkpoint epsilons vary; do not copy extreme values across kernels/precision.','open','supported_v2')
add('moe','layout',None,'S14 LATENT G6_INSTRUCTOR','Production dense versus MoE remains open; G6 tiny benchmark is MoE.','open','partially_supported',['dense','standard_moe','latent_moe'])
for k in ['num_routed_experts','num_experts_per_token','num_shared_experts','routed_expert_intermediate_size','shared_expert_intermediate_size','latent_hidden_size']:add('moe',k,None,'S14 REF_NEMOTRON REF_KIMI','Separate expert count, activated count, FFN width, shared width and latent width.','open','partially_supported')
add('moe','latent_output_normalization',None,'REF_KIMI','Kimi exposes latent_moe_use_norm; exact placement needs model code/paper, not field-name guessing.','open','not_implemented')
add('moe','expert_activation',None,'REF_OLMOE REF_KIMI REF_NEMOTRON','References differ (SiLU/SiTU/ReLU2); a new activation needs implementation checks.','open','partially_supported',['swiglu','situ_glu','relu2'])
add('router','score_function',None,'REF_OLMOE REF_MIMO REF_DEEPSEEK','Separate score transform from expert selection and selected-weight normalization.','open','partially_supported',['softmax','sigmoid','sqrtsoftplus'])
add('router','selection_bias_enabled',True,'S14','Course suggests bias used ONLY for selection, not changing mixture weights.','course_direction','not_implemented')
add('router','selection_bias_update_rate',0.001,'S14','Approximate course starting value; remains a hypothesis, not frozen.','reference_hypothesis','not_implemented')
add('router','sequence_aux_loss_coefficient',0.0001,'S14','Approximate course sequence-level starting value; differs from our current whole-window auxiliary.','reference_hypothesis','not_implemented')
add('router','load_count_scope','global_batch','S14','Whole-batch load accounting requires correct distributed reduction semantics.','course_direction','partially_supported')
for k in ['normalize_selected_weights','routed_scaling_factor','expert_groups','selected_groups']:add('router',k,None,'REF_OLMOE REF_LFM REF_MIMO REF_NEMOTRON','Expose independent routing semantics; checkpoint settings differ.','open','partially_supported')
add('router','compute_dtype','fp32','S14','Course direction; a released checkpoint with BF16 router does not override it.','course_direction','supported_v2')
add('router','drop_tokens',False,'S14','Dropless processing.','course_direction','supported_v2')
add('router','dispatch_backend',None,'S14','Grouped GEMMs are proposed; current dispatch is a slow Python reference.','open','not_implemented')
add('router','freeze_during_rl',True,'S14','Applies only to a future RL phase, never freeze during base pretraining by accident.','course_direction','not_implemented')
add('output_head','kind',None,'S9','Dense, low-rank or Kronecker-style head needs matched-quality proxy comparison.','open','partially_supported',['dense','low_rank','kronecker_factorized'])
add('output_head','tie_to_input',False,'S9 KE','No directly compatible learned token table in our Kronecker input.','confirmed_constraint','supported_v2')
add('output_head','factor_rank',None,'S9','Conditional: only for selected factored head.','open','not_implemented')
add('loss','softmax','exact_full_vocabulary','S9','Keep exact objective; vocabulary approximation is not the intended escape.','course_direction','supported_v2')
add('loss','implementation','chunked_recompute','S9 TEAM5','Current reference limits materialized/saved logits with token chunks.','prototype_default','supported_v2',['chunked_recompute','fused_exact'])
add('loss','chunk_tokens',None,'S9','Sweep memory versus throughput on target hardware.','open','supported_v2')
add('loss','normalization','valid_target_tokens','S10','Global contributing-token denominator, not mean of microbatch means.','course_direction','supported_v2')
for k in ['logit_stability_method','z_loss_coefficient','softcap_value']:add('loss',k,None,'S9','Stability alternatives require their own proxy test and exact objective definition.','open','not_implemented')
add('mtp','intended',True,'S9','Course treats MTP as an intended architectural direction; implementation absent.','course_direction','not_implemented')
for k in ['head_count','head_type','loss_coefficient','share_output_head','acceptance_pass_bar']:add('mtp',k,None,'S9 REF_MIMO REF_GLM REF_NEMOTRON','Head count/cost/acceptance unresolved; num_nextn fields in configs are not automatically full decoder-depth counts.','open','not_implemented')
add('optimizer','policy','muon_adamw','G6_INSTRUCTOR','Latest G6 benchmark clarification; retain AdamW-only experimental control.','benchmark_direction','supported_v2',['adamw','muon_adamw'])
for role,kind in [('body_2d','muon'),('embedding','adamw'),('output_head','adamw'),('norm_and_bias','adamw')]:add('optimizer.assignment',role,kind,'G6_INSTRUCTOR','Role-based allocation overrides mere tensor rank for embedding/head.','benchmark_direction','supported_v2')
for role in ['body','embedding','output_head','router']:
 add('optimizer.learning_rates',role,None,'S11 TEAM5','Tune and report role-specific rates; V2 separates optimizers but not every module role.','open','partially_supported')
add('optimizer','norm_bias_decay',0.0,'S11','Exclude normalization scales and biases from decay.','course_direction','supported_v2')
add('optimizer','embedding_decay',None,'S11','Kronecker projection/factor decay remains an explicit ablation.','open','partially_supported')
add('optimizer','body_decay',None,'S11','Tune with learning rate: their product controls decay timescale.','open','supported_v2')
add('schedule','kind','warmup_stable_decay','S11','Production direction supporting stop/branch/continue; tiny controls may differ.','course_direction','supported_v2')
for k in ['warmup_steps','stable_steps','decay_steps','minimum_lr_ratio']:add('schedule',k,None,'S11','Production schedule follows budget; toy 5/35/10 demonstration is not a prescribed recipe.','open','partially_supported')
add('training','seed',1234,'CURRENT_INSTRUCTOR','Exact week1 reproducibility seed.','confirmed_constraint','supported_v2')
for k in ['global_batch','micro_batch','gradient_clip_threshold','mfu_stop_threshold']:add('training',k,None,'S10','Choose from hardware measurement, gradient norm distribution and predeclared acceptance.','open','partially_supported' if k!='mfu_stop_threshold' else 'not_implemented')
for k in ['parameter_dtype','compute_dtype','gradient_dtype','optimizer_state_dtype','expert_storage_dtype','kv_cache_dtype']:add('precision',k,None,'S10 S12 REF_MIMO REF_GLM REF_KIMI','Separate arithmetic/storage/cache roles; exported quantization metadata is not a from-scratch recipe.','open','partially_supported')
add('reversibility','desired_benchmark_method','midpoint','G6_INSTRUCTOR S13','Source equations found in Session13 pp59-60; current runtime has only additive coupling.','benchmark_direction','not_implemented')
add('reversibility','forward_equation','p[l+1] = p[l-1] + 2*h*f_l(p[l])','S13 MIDPOINT_PAPER','Course explicit midpoint equation, not additive split F/G.','course_direction','not_implemented')
add('reversibility','inverse_equation','p[l-1] = p[l+1] - 2*h*f_l(p[l])','S13 MIDPOINT_PAPER','Course inverse; resolve starting/boundary states and exact block definition.','course_direction','not_implemented')
for k in ['step_size','blend_coefficient','startup_rule','boundary_state_policy','inverse_error_pass_bar']:add('reversibility',k,None,'S13','Do not copy historical h=0.25/blend=0.5; stability and exact method need new tests.','open','not_implemented')
add('reversibility','deterministic_recompute',True,'S13','Recomputed functions must match forward, including router decisions and RNG behavior.','course_direction','partially_supported')
for k in ['checkpoint_policy','checkpoint_layer_ids']:add('activation_memory',k,None,'S10 S13','Separate generic activation checkpointing from reversible reconstruction and checkpoint-file saving.','open','partially_supported')
for k in ['data_parallel_degree','tensor_parallel_degree','pipeline_parallel_degree','context_parallel_degree','expert_parallel_degree','zero_stage','offload_policy','pipeline_schedule','gradient_bucket_bytes']:add('distributed',k,None,'S12 S13 S14','Candidate depends on final shape, hardware, activations and architecture; course dense and MoE examples differ.','open','not_implemented')
add('distributed','tensor_parallel_inside_node',True,'S13','If tensor parallelism is used, keep its frequent communication within node.','course_direction','not_implemented')
add('distributed','sequence_parallel_with_tp',True,'S13','Conditional requirement when TP enabled.','course_direction','not_implemented')
for k in ['gradient_norm','update_weight_ratio_by_layer','communication_fraction','expert_assignment_counts']:add('logging',k,True,'S10 S11 S12 S14','Observability from step one; communication/MFU and layer aggregation need G6/G8 integration.','course_direction','partially_supported')
for k in ['hardware_gpu','gpus_per_node','nodes','serving_memory_limit']:add('hardware',k,None,'CURRENT_INSTRUCTOR S12 S14','Measure local pilot separately from final H100/B200 deployment planning.')
add('benchmark_profile','routed_experts',8,'G6_INSTRUCTOR','G6 small benchmark topology, not automatically production dimensions.','benchmark_direction','supported_v2')
add('benchmark_profile','top_k',2,'G6_INSTRUCTOR','Expert selection count, distinct from generation top_k.','benchmark_direction','supported_v2')
add('benchmark_profile','shared_experts',1,'G6_INSTRUCTOR','G6 small benchmark topology.','benchmark_direction','supported_v2')
(R/'config.json').write_text(json.dumps(c,indent=2)+'\n',encoding='utf-8')
# Normalize a selected field comparison without pretending all implementations share semantics.
keys=['vocab_size','hidden_size','num_hidden_layers','num_attention_heads','num_key_value_heads','head_dim','intermediate_size','moe_intermediate_size','num_experts','n_routed_experts','num_experts_per_tok','num_experts_per_token','num_shared_experts','n_shared_experts','moe_latent_size','routed_expert_hidden_size','latent_moe_use_norm','norm_topk_prob','moe_renormalize','scoring_func','moe_router_activation_func','moe_router_dtype','routed_scaling_factor','num_nextn_predict_layers','max_position_embeddings','tie_word_embeddings']
summary={}
for name in manifest:
 full=json.loads((R/f'reference_configs/{name}.json').read_text());text=full.get('text_config',full)
 d={k:text[k] for k in keys if k in text};d['text_config_nested']='text_config' in full
 for k in ['layer_types','layers_block_type','mlp_layer_types','hybrid_layer_pattern']:
  if k in text:d[k+'_summary']={'length':len(text[k]),'counts':dict(collections.Counter(map(str,text[k])))}
 summary[name]=d
(R/'reference_comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
print('Wrote sourced design proposal and exact-field comparison; NO runtime changes')
