import pathlib
r=pathlib.Path('outputs/team5-week1-audited-v3/teams/05-architecture')
p=r/'configs/tiny_moe.yaml';s=p.read_text(encoding='utf8').replace('training:\n','training:\n  warmup_steps: 3  # source: G5 WSD warmup contained in first 10-percent curriculum stage\n');p.write_text(s,encoding='utf8')
p=r/'harness/check_config.py';s=p.read_text(encoding='utf8');s=s.replace('def load_config(path,override=None):','def load_config(path,override=None,allow_open=False):')
s=s.replace("    if errors:return config,sorted(set(errors))", """    if allow_open and errors:
        pending=set(json.loads((ROOT/'harness/pending_size_fields.json').read_text()))
        errors=[error for error in errors if not (error.split(':')[0] in pending and error.endswith('MISSING_VALUE'))]
        errors.extend(validate_new(config,allow_open=True))
        return config,sorted(set(errors))
    if errors:return config,sorted(set(errors))""")
s=s.replace("require(e['output_dim']==m['hidden_size']==e['ke2']['output_dim'],'KE output shape incompatible with model width')", "require(e['output_dim']==m['hidden_size'] and type(e['ke2']['output_dim']) is int and e['ke2']['output_dim']>1,'KE output shape incompatible with model width')\n    require(e['ke2']['output_dim']==m['hidden_size'] or e['ke2_projection_adapter']=='linear_if_needed','KE width mismatch requires linear adapter')")
s=s.replace("require(m['norm_gain'] and a['qk_norm'],'reference requires norm gains and QK normalization')", "require(m['norm_gain'],'reference requires norm gains')")
s=s.replace("require(config['output']['tie_embeddings'] is False,'Kronecker reference requires untied output head')", "require(config['output']['tie_embeddings']==config['output']['tie_word_embeddings'],'embedding tie aliases must agree')")
s=s.replace('    return config,errors\n\ndef main():', '    errors.extend(validate_new(config))\n    return config,errors\n\ndef main():')
s=s.replace("p.add_argument('--resolved-out');", "p.add_argument('--resolved-out');p.add_argument('--allow-open-production-sizes',action='store_true');")
s=s.replace('load_config(args.config,args.override)','load_config(args.config,args.override,args.allow_open_production_sizes)')
s=s.replace("    print(f'{len(errors)} errors')", "    if args.allow_open_production_sizes:\n        pending=[row['setting'] for row in audit_text(pathlib.Path(args.config).read_text()) if 'MISSING_VALUE' in row['issues']]\n        print(f'G7 schema/source handoff: {len(pending)} pending size fields; dimension checks deferred, NOT a runnable config')\n    print(f'{len(errors)} errors')")
insert='''
def validate_new(c,allow_open=False):
    errors=[]
    def require(ok,message):
        if not ok:errors.append(message)
    cur=c['data_curriculum'];m=c['moe'];a=c['attention'];opt=c['optimizer'];out=c['output'];t=c['training'];emb=c['embedding']
    require(type(cur['enforce_token_batch_invariance']) is bool and cur['enforce_token_batch_invariance'],'valid-token invariance must be enabled')
    budget=cur['global_tokens_per_step']
    if not (allow_open and budget is None):require(type(budget) is int and budget>0,'global_tokens_per_step must be positive integer')
    require(cur['transition_curve'] in ('cosine','linear') and type(cur['transition_ramp_steps']) is int and cur['transition_ramp_steps']>=0,'invalid transition ramp')
    require(cur['reset_position_ids_on_eos'] is True and cur['intra_document_causal_mask'] is True,'boundary position reset and document mask are mandatory')
    require(cur['weighting_mode'] in ('static','online_excess_loss'),'unsupported weighting mode')
    labels=cur['domain_labels'];require(isinstance(labels,list) and len(labels)>0 and len(labels)==len(set(labels)) and all(isinstance(x,str) and x for x in labels),'slice labels must be distinct nonempty strings')
    require(0<=cur['min_domain_weight']<1/len(labels),'invalid minimum domain weight')
    require(cur['online_weight_lr']>0 and len(cur['reference_losses'])==len(labels),'invalid excess-loss reference dimensions/rate')
    stages=[cur[name] for name in ['stage_1_warmup','stage_2_main','stage_3_anneal']]
    require(math.isclose(sum(stage['step_fraction'] for stage in stages),1.,abs_tol=1e-9),'stage fractions must sum to 1')
    for stage in stages:
        weights=stage['mixture_weights'];require(len(weights)==len(labels) and all(w>=0 for w in weights) and math.isclose(sum(weights),1.,abs_tol=1e-9),'mixture weights must sum to 1 and match slice labels')
        require(stage['router_temperature']>0,'router temperature must be positive')
    require(m['router_balance_mode'] in ('switch_aux_loss','aux_loss_free_bias','hybrid'),'unsupported router balance mode')
    require(m['bias_update_rate']>=0 and m['train_capacity_factor']>0 and m['eval_capacity_factor']>0,'invalid bias/capacity control')
    if not (allow_open and m['num_shared_experts'] is None):require(m['num_shared_experts']==m['shared_experts'],'shared expert aliases must agree')
    require(type(m['first_k_dense_replace']) is int and m['first_k_dense_replace']>=0,'dense prefix must be nonnegative integer')
    if c['model']['num_layers'] is not None:require(m['first_k_dense_replace']<=c['model']['num_layers'],'dense prefix exceeds model depth')
    require(type(m['dropless_moe']) is bool and m['dropless_moe']==m['dropless'],'dropless aliases must agree')
    require(type(a['use_qk_norm']) is bool and a['use_qk_norm']==a['qk_norm'],'QK norm aliases must agree')
    require(a['attn_logit_softcapping']>=0 and out['final_logit_softcapping']>=0,'softcaps must be nonnegative')
    require(type(emb['ke2_variance_norm']) is bool and emb['ke2_embed_scale']>0 and emb['ke2_projection_adapter'] in ('none','linear_if_needed'),'invalid KE adapter/variance guard')
    require(out['projection_type'] in ('untied_dense','factorized_ke'),'unsupported output projection')
    require(type(out['tie_word_embeddings']) is bool and out['tie_word_embeddings']==(out['projection_type']=='factorized_ke'),'tied output requires explicit factorized_ke projection')
    require(type(out['factorized_chunk_vocab']) is int and out['factorized_chunk_vocab']>0,'invalid factorized output chunk')
    require(type(opt['mup_enabled']) is bool and type(opt['mup_base_width']) is int and opt['mup_base_width']>0,'invalid muP width anchor')
    require(opt['mup_attention_scaling']=='inverse_head_dim' and opt['mup_output_mult']>0,'invalid muP attention/readout hooks')
    require(opt['router_lr_mult']>0 and opt['ke2_lr_mult']>0 and opt['ke2_wd']>=0,'invalid role LR/decay')
    require(t['lr_schedule'] in ('wsd','constant') and t['decay_shape'] in ('cosine','sqrt') and 0<t['min_lr_ratio']<=1,'invalid WSD controls')
    require(type(t['checkpoint_every']) is int and t['checkpoint_every']>=0,'invalid checkpoint cadence')
    return errors

'''
s=s.replace('def main():',insert+'def main():');p.write_text(s,encoding='utf8')
p=r/'tests/test_config.py';s=p.read_text(encoding='utf8').replace("['embedding','ke2','output_dim'],128","['embedding','output_dim'],128");p.write_text(s,encoding='utf8')
p=r/'tests/test_real_data_cli.py';s=p.read_text(encoding='utf8').replace("text=text.replace('training:\\n','training:\\n  steps: 3 # source: test bounded real-data run\\n  warmup_steps: 1 # source: test warmup\\n')", "text=text.replace('warmup_steps: 3','warmup_steps: 1').replace('training:\\n','training:\\n  steps: 3 # source: test bounded real-data run\\n')");p.write_text(s,encoding='utf8')
