import pathlib,re,json,sys
r=pathlib.Path('outputs/team5-week1-audited-v3-attention/teams/05-architecture')
p=r/'configs/config_v0.yaml';s=p.read_text(encoding='utf8')
for field in ['tie_word_embeddings','tie_embeddings','projection_type']:s=re.sub(r'^  '+field+r':.*\n','',s,flags=re.M)
p.write_text(s,encoding='utf8')
p=r/'harness/check_config.py';s=p.read_text(encoding='utf8').replace("a['head_dim']","a['qk_head_dim']").replace("a['type']=='gqa'", "a['mechanism'] in ('gqa','mha','mqa','mla','sliding_window_hybrid','diff_attn')").replace("m['norm_position']=='pre'", "m['norm_placement'] in ('pre_norm','peri_norm')").replace("c['model']['norm_position']=='pre'", "c['model']['norm_placement'] in ('pre_norm','peri_norm')")
s=s.replace("o['routed_intermediate_size']","o['moe_intermediate_size']").replace("o['normalize_selected_weights']","o['norm_topk_prob']").replace("o['output_scale']","o['routed_scaling_factor']").replace("m['output_scale']","m['routed_scaling_factor']")
s=s.replace("o['router_score_function']=='softmax'", "o['scoring_func'] in ('softmax','sigmoid')").replace("m['router_score_function']=='softmax'", "m['scoring_func'] in ('softmax','sigmoid')")
s=s.replace("config['output']['tie_embeddings'],",'')
s=re.sub(r"    require\(config\['output'\]\['tie_embeddings'\].*\n",'',s)
s=re.sub(r"    require\(out\['projection_type'\].*\n",'',s);s=re.sub(r"    require\(type\(out\['tie_word_embeddings'\]\).*\n",'',s)
s=s.replace("require(m['hidden_size']==a['query_heads']*a['qk_head_dim'],'hidden_size must equal query_heads * head_dim')", "require(a['qk_head_dim']>0,'QK head dimension must be positive; projected query width may differ from hidden size')")
s=s.replace("require(a['query_heads']%a['kv_heads']==0,'GQA query_heads must divide by kv_heads')", "require(a['mechanism'] in ('mha','mqa','mla') or a['query_heads']%a['kv_heads']==0,'GQA-family heads must divide by kv_heads')")
s=s.replace("require(a['qk_head_dim']%2==0,'RoPE head_dim must be even')", "require(a['mechanism']=='mla' or int(a['qk_head_dim']*a['partial_rotary_factor'])%2==0,'Rotary QK subdimension must be even')")
s=s.replace("config['optimizer']['policy'] in ('adamw','muon_adamw')", "config['optimizer']['optimizer_type'] in ('adamw','muon_adamw_hybrid')").replace("opt['policy'] in ('adamw','muon_adamw')", "opt['optimizer_type'] in ('adamw','muon_adamw_hybrid')")
s=s.replace("t['precision']=='fp32'", "config['precision']['compute_dtype']=='float32'",1)
s=s.replace("t['precision']=='fp32'", "c['precision']['compute_dtype']=='float32'")
s=s.replace("for key in ['eval_every','flush_every']", "for key in ['flush_every']").replace("['steps','batch_size','eval_every','flush_every']", "['steps','batch_size','flush_every']")
s=s.replace("t['lr_schedule']", "c['scheduler']['type']").replace("t['decay_shape']", "c['scheduler']['decay_style']").replace("t['min_lr_ratio']", "c['scheduler']['min_lr_ratio']").replace("('cosine','sqrt')", "('cosine','sqrt_1_minus_t')").replace("t['checkpoint_every']", "c['checkpointing']['save_every_steps']")
s=s.replace('    errors.extend(validate_new(config))', '    errors.extend(validate_new(config))\n    errors.extend(validate_completion(config))')
s=s.replace('errors.extend(validate_new(config,allow_open=True))','errors.extend(validate_new(config,allow_open=True));errors.extend(validate_completion(config,allow_open=True))')
insert='''
def validate_completion(c,allow_open=False):
    errors=[]
    def require(ok,message):
        if not ok:errors.append(message)
    a=c['attention'];model=c['model'];moe=c['moe'];d=c['distributed'];e=c['evaluation'];p=c['precision'];cur=c['data_curriculum'];cp=c['checkpointing'];heads=c['embeddings_ke2']
    require(a['mechanism'] in ('gqa','mha','mqa','mla','sliding_window_hybrid','diff_attn'),'unknown attention mechanism')
    require(model['norm_placement'] in ('pre_norm','peri_norm'),'unknown norm placement')
    require(model['residual_init_scale_mode'] in ('none','depth_scaled'),'unknown residual init scale')
    require(type(model['ffn_multiple_of']) is int and model['ffn_multiple_of']>0,'ffn_multiple_of must be positive')
    for value in [model['d_ff'],moe['moe_intermediate_size'],moe['shared_intermediate_size']]:
        if value is not None:require(type(value) is int and value>0 and value%model['ffn_multiple_of']==0,'dense/expert FFN widths must be positive aligned multiples')
    require(type(moe['moe_layer_freq']) is int and moe['moe_layer_freq']>0,'invalid MoE layer frequency')
    require(moe['scoring_func'] in ('softmax','sigmoid') and type(moe['norm_topk_prob']) is bool and moe['routed_scaling_factor']>0,'invalid routing score/scale')
    require(type(moe['n_group']) is int and type(moe['topk_group']) is int and 1<=moe['topk_group']<=moe['n_group'],'invalid router group budget')
    if moe['num_experts'] is not None and moe['num_experts_per_tok'] is not None:require(moe['num_experts']%moe['n_group']==0 and moe['num_experts_per_tok']<=moe['topk_group']*(moe['num_experts']//moe['n_group']),'expert groups cannot supply requested top-k')
    for key in ['qk_head_dim','v_head_dim','sliding_window_size','kv_lora_rank','q_lora_rank','qk_rope_head_dim']:
        if a[key] is not None:require(type(a[key]) is int and a[key]>0,'attention.'+key+' must be positive integer')
    require(type(a['global_attn_every_n_layers']) is int and a['global_attn_every_n_layers']>0,'invalid local/global period')
    require(type(a['num_sink_tokens']) is int and a['num_sink_tokens']>=0,'invalid sink count')
    require(type(a['kv_sharing_group_size']) is int and a['kv_sharing_group_size']>0,'invalid sharing group size')
    if model['num_layers'] is not None:require(model['num_layers']%a['kv_sharing_group_size']==0,'layer count must divide into KV-sharing groups')
    require(0<a['partial_rotary_factor']<=1,'partial_rotary_factor must lie in (0,1]')
    if a['mechanism']=='mla':
        if a['qk_nope_head_dim'] is not None:require(type(a['qk_nope_head_dim']) is int and a['qk_nope_head_dim']>=0,'invalid MLA nonrotary dimension')
        if all(a[key] is not None for key in ['qk_head_dim','qk_nope_head_dim','qk_rope_head_dim']):require(a['qk_head_dim']==a['qk_nope_head_dim']+a['qk_rope_head_dim'] and a['qk_rope_head_dim']%2==0,'MLA QK must equal content+even rotary dimensions')
    elif a['qk_head_dim'] is not None:
        rotary=a['qk_head_dim']*a['partial_rotary_factor'];require(rotary==int(rotary) and rotary>=2 and int(rotary)%2==0,'partial rotary width must be a positive even integer')
    scaling=a['rope_scaling'];require(scaling['type'] in ('none','linear') and scaling['factor']>=1,'only none/linear RoPE scaling implemented')
    if scaling['original_max_position_embeddings'] is not None:require(type(scaling['original_max_position_embeddings']) is int and scaling['original_max_position_embeddings']>0,'invalid original context size')
    require(heads['lm_head_mode'] in ('untied_dense','factorized_ke2_head'),'tied_dense is incompatible with the required Kronecker embedding; use factorized_ke2_head for functional tying')
    require(type(heads['mtp_num_heads']) is int and heads['mtp_num_heads']>=0 and heads['mtp_loss_weight']>=0,'invalid MTP settings')
    for key in ['dp_size','ep_size','tp_size','cp_size']:
        if d[key] is not None:require(type(d[key]) is int and d[key]>0,'invalid 4D topology size: '+key)
    require(type(d['activation_checkpointing']) is bool,'activation_checkpointing must be boolean')
    require(cur['packing_mode']=='document_isolated','only byte-accounted document-isolated packing is implemented')
    require(cur['fim_rate']==0,'positive FIM rate needs an agreed tokenizer marker/data contract; unsupported rather than silently ignored')
    require(type(cur['stage_rng_seed_stride']) is int and cur['stage_rng_seed_stride']>=0,'invalid stage RNG stride')
    require(all(p[key]=='float32' for key in ['param_dtype','compute_dtype','grad_reduce_dtype','router_dtype','loss_dtype']) and p['allow_tf32'] is False,'reference precision requires FP32 and TF32 disabled')
    require(type(cp['save_every_steps']) is int and cp['save_every_steps']>=0 and type(cp['keep_last_n']) is int and cp['keep_last_n']>0,'invalid checkpoint cadence/retention')
    require(type(cp['save_optimizer_state']) is bool and type(cp['save_rng_and_dataloader_state']) is bool,'invalid checkpoint state flags')
    require(type(e['eval_every_steps']) is int and e['eval_every_steps']>0 and type(e['eval_batches']) is int and e['eval_batches']>0,'invalid evaluation budget/cadence')
    require(e['exclude_aux_loss_from_val'] is True and e['compute_token_ppl'] is True and e['compute_bpb'] is True,'held-out CE-only PPL/BPB are mandatory')
    return errors

'''
s=s.replace('def main():',insert+'def main():');p.write_text(s,encoding='utf8')
# Adapt assertions whose old fields have been deliberately replaced by canonical fields.
p=r/'tests/test_config.py';s=p.read_text(encoding='utf8').replace("['attention','head_dim']","['attention','qk_head_dim']").replace("['training','precision']","['precision','compute_dtype']");p.write_text(s,encoding='utf8')
sys.path.insert(0,str(r/'harness'));from source_audit import audit_text
rows=audit_text((r/'configs/config_v0.yaml').read_text(encoding='utf8'));(r/'harness/schema_fields.json').write_text(json.dumps([row['setting'] for row in rows],indent=2));(r/'harness/pending_size_fields.json').write_text(json.dumps([row['setting'] for row in rows if 'MISSING_VALUE' in row['issues']],indent=2))
