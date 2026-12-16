"""Comment-aware YAML checker. Open production fields are errors, never waived."""
import argparse, copy, json, math, pathlib, sys
import yaml
from source_audit import audit_text
ROOT=pathlib.Path(__file__).resolve().parents[1]

def merge(a,b):
    for k,v in b.items():
        if k not in a: raise ValueError('Unknown override field: '+k)
        if isinstance(v,dict):
            if not isinstance(a[k],dict): raise ValueError('Override type mismatch: '+k)
            merge(a[k],v)
        else:a[k]=v
    return a

def load_config(path,override=None,allow_open=False):
    text=pathlib.Path(path).read_text(encoding='utf-8-sig'); rows=audit_text(text)
    config=yaml.safe_load(text); effective={r['setting']:r for r in rows}
    expected=set(json.loads((ROOT/'harness/schema_fields.json').read_text()))
    if set(effective)!=expected:raise ValueError('Schema fields missing/unknown: '+str(sorted(set(effective)^expected)))
    if override:
        extra=pathlib.Path(override).read_text(encoding='utf-8-sig')
        for row in audit_text(extra):
            if row['setting'] not in effective:raise ValueError('Unknown override: '+row['setting'])
            effective[row['setting']]=row
        merge(config,yaml.safe_load(extra))
    # Missing source in BASE is never repaired by an overlay.
    errors=[r['setting']+': MISSING_SOURCE in base' for r in rows if 'MISSING_SOURCE' in r['issues']]
    errors += [r['setting']+': '+','.join(r['issues']) for r in effective.values() if r['issues']]
    if allow_open and errors:
        pending=set(json.loads((ROOT/'harness/pending_size_fields.json').read_text()))
        errors=[error for error in errors if not (error.split(':')[0] in pending and error.endswith('MISSING_VALUE'))]
        errors.extend(validate_new(config,allow_open=True))
        return config,sorted(set(errors))
    if errors:return config,sorted(set(errors))
    m=config['model'];a=config['attention'];e=config['embedding'];o=config['moe'];t=config['training'];v=config['tokenizer']
    def require(ok,message):
        if not ok:errors.append(message)
    require(config['meta']['schema_version']==1 and config['meta']['profile'] in ('production_open','tiny_reference'),'unsupported schema/profile')
    def check_scalars(obj,path=''):
        for key,value in obj.items():
            name=path+'.'+key if path else key
            if isinstance(value,dict):check_scalars(value,name)
            elif isinstance(value,float):require(math.isfinite(value),name+' must be finite')
    check_scalars(config)
    for value in [m['norm_gain'],a['qk_norm'],a['bias'],o['normalize_selected_weights'],o['dropless'],config['output']['tie_embeddings'],config['optimizer']['muon']['nesterov']]:require(type(value) is bool,'boolean setting has wrong type')
    for name,value in [('hidden_size',m['hidden_size']),('num_layers',m['num_layers']),('query_heads',a['query_heads']),('kv_heads',a['kv_heads']),('head_dim',a['head_dim']),('experts',o['num_experts']),('top_k',o['num_experts_per_tok']),('sequence_length',t['sequence_length']),('steps',t['steps']),('batch_size',t['batch_size']),('routed_ffn',o['routed_intermediate_size']),('shared_ffn',o['shared_intermediate_size']),('latent_size',o['latent_size'])]:
        require(type(value) is int and value>0,name+' must be a positive integer')
    if errors:return config,errors
    require(m['hidden_size']==a['query_heads']*a['head_dim'],'hidden_size must equal query_heads * head_dim')
    require(a['query_heads']%a['kv_heads']==0,'GQA query_heads must divide by kv_heads')
    require(a['head_dim']%2==0,'RoPE head_dim must be even')
    require(o['num_experts_per_tok']<=o['num_experts'],'top_k exceeds expert count')
    require(type(o['shared_experts']) is int and o['shared_experts']>=0,'shared_experts must be nonnegative integer')
    require(v['pad_multiple'] in (64,128),'vocab pad_multiple must be 64 or 128')
    require(v['padded_vocab_size']==((v['vocab_size']+v['pad_multiple']-1)//v['pad_multiple'])*v['pad_multiple'],'invalid padded vocabulary')
    for key in ['bos_id','eos_id','pad_id']:require(0<=v[key]<v['vocab_size'],key+' out of vocabulary')
    require(e['output_scale']>0,'embedding output_scale must be positive')
    require(e['output_dim']==m['hidden_size'] and type(e['ke2']['output_dim']) is int and e['ke2']['output_dim']>1,'KE output shape incompatible with model width')
    require(e['ke2']['output_dim']==m['hidden_size'] or e['ke2_projection_adapter']=='linear_if_needed','KE width mismatch requires linear adapter')
    require(e['ke2']['layout']=='batch_sequence_hidden' and e['ke2']['adapter']=='none','unsupported KE layout/adapter')
    require(e['ke2']['status'] in ('pending_g4','reference_only','delivered'),'invalid KE2 status')
    require(e['type']=='kronecker' and e['implementation']=='reference_v1','only reference Kronecker v1 executable; KE2 integration requires adapter review')
    if config['meta']['profile']=='production_open':require(e['ke2']['status']=='delivered','production KE2 contract not delivered')
    require(t['precision']=='fp32','only fp32 reference precision implemented; bf16/fp8 require separate validation')
    require(0<m['norm_eps']<=0.001,'norm_eps out of stable reference bounds')
    require(config['optimizer']['embedding_weight_decay']==config['optimizer']['ke2_wd'],'embedding decay alias must equal ke2_wd')
    require(config['optimizer']['policy'] in ('adamw','muon_adamw'),'unsupported optimizer policy')
    ad=config['optimizer']['adamw'];mu=config['optimizer']['muon']
    require(0<ad['eps']<=0.001 and 0<mu['eps']<=0.001,'optimizer epsilon out of bounds')
    require(type(mu['ns_steps']) is int and mu['ns_steps']>0 and 0<=mu['momentum']<1,'invalid Muon iterations/momentum')
    require(ad['weight_decay']>=0 and mu['weight_decay']>=0,'negative weight decay')
    require(0<=ad['beta1']<1 and 0<=ad['beta2']<1,'AdamW betas invalid')
    require(ad['learning_rate']>0 and mu['learning_rate']>0,'learning rates must be positive')
    require(m['residual']=='standard','midpoint/reversible is not implemented by this reference harness')
    require(m['norm_type']=='rmsnorm' and m['norm_position']=='pre','unsupported normalization option')
    require(o['activation']=='swiglu' and o['router_score_function']=='softmax','unsupported expert/router function')
    require(m['norm_gain'],'reference requires norm gains')
    require(a['type']=='gqa' and a['dropout']==0 and a['bias'] is False,'unsupported reference attention option')
    require(a['rope_theta']>1,'rope_theta must exceed one')
    require(o['type'] in ('standard','latent'),'unsupported MoE type')
    require(type(o['dropless']) is bool and o['output_scale']>0,'invalid dropless/output scale')
    require(o['aux_coefficient']>=0 and o['router_z_coefficient']>=0,'negative router loss coefficient')
    require(config['output']['logit_z_coefficient']>=0 and config['output']['loss_chunk_tokens']>0,'invalid output loss settings')
    require(config['output']['tie_embeddings']==config['output']['tie_word_embeddings'],'embedding tie aliases must agree')
    require(t['gradient_clip']>0 and 0<=t['warmup_steps']<=t['steps'],'invalid clipping/warmup')
    for key in ['eval_every','flush_every']:require(type(t[key]) is int and t[key]>0,key+' must be positive')
    require(type(config['explainability']['logit_lens_every_steps']) is int and config['explainability']['logit_lens_every_steps']>0,'invalid logit lens cadence')
    require(config['data']['mode'] in ('deterministic_slice','full'),'unsupported data mode')
    require(config['data']['bpb_denominator']=='exact_scored_token_bytes' and config['data']['document_attention']=='isolated' and config['data']['loss_normalization']=='valid_tokens','unsupported data accounting')
    d=config['distributed'];cur=config['data_curriculum'];xai=config['explainability']
    require(type(d['zero_stage']) is int and d['zero_stage'] in (0,3),'zero_stage must be 0 or 3 in this contract')
    require(d['moe_sharding_strategy']=='expert_data_parallel','unsupported MoE sharding strategy')
    for key in ['zero3_shard_dense_params','keep_router_in_fp32_under_zero','overlap_comm']:require(type(d[key]) is bool,'distributed.'+key+' must be boolean')
    if d['zero_stage']==3:
        require(d['keep_router_in_fp32_under_zero'] is True,'ZeRO-3 requires FP32 router pinning')
        require(d['zero3_shard_dense_params'] is True,'ZeRO-3 contract requires dense parameter sharding')
    for key in ['stage3_param_persistence_threshold','reduce_bucket_size_elements','stage3_prefetch_bucket_size_elements']:
        require(type(d[key]) is int and d[key]>=0,'distributed.'+key+' must be nonnegative integer elements')
    if d['zero_stage']==0:require(d['overlap_comm'] is False,'stage-0 deterministic reference disables communication overlap')
    require(type(cur['enabled']) is bool,'data_curriculum.enabled must be boolean')
    names=['stage_1_warmup','stage_2_main','stage_3_anneal'];stages=[cur[name] for name in names]
    fractions=[stage['step_fraction'] for stage in stages]
    require(all(type(f) in (int,float) and math.isfinite(f) and f>0 for f in fractions) and math.isclose(sum(fractions),1.,rel_tol=0,abs_tol=1e-9),'curriculum fractions must be positive and sum to 1.0')
    lengths=[stage['seq_len'] for stage in stages];thetas=[stage['rope_theta'] for stage in stages];coeffs=[stage['moe_aux_loss_coeff'] for stage in stages]
    require(all(type(n) is int and n>0 for n in lengths),'curriculum seq_len must be positive integers')
    require(lengths==sorted(lengths) and max(lengths)<=t['sequence_length'],'curriculum seq_len must be non-decreasing and <= training.sequence_length')
    require(all(theta>1 for theta in thetas) and thetas==sorted(thetas),'curriculum rope_theta must be >1 and non-decreasing')
    require(all(coeff>=0 for coeff in coeffs) and coeffs==sorted(coeffs,reverse=True),'curriculum auxiliary coefficients must be nonnegative and non-increasing')
    for key in ['enabled','track_perplexity_and_bpb','track_residual_cosine_sim','track_attention_entropy','track_moe_router_metrics','enable_logit_lens']:require(type(xai[key]) is bool,'explainability.'+key+' must be boolean')
    require(xai['track_perplexity_and_bpb'] is True,'PPL/BPB are mandatory first-class metrics in this schema')
    require(type(xai['tap_every_steps']) is int and xai['tap_every_steps']>0,'tap_every_steps must be positive')
    points=xai['sae_tap_points'];require(isinstance(points,list) and len(points)==len(set(points)) and set(points)<= {'resid_mid','mlp_out','moe_router_logits'},'unknown/duplicate SAE tap point')
    probe=xai['sae_probe'];require(type(probe['enabled']) is bool,'sae_probe.enabled must be boolean')
    require(probe['kind'] in ('random_topk_reference','trained_topk'),'unsupported native SAE probe kind')
    require(type(probe['feature_count']) is int and type(probe['top_k']) is int and 0<probe['top_k']<=probe['feature_count'],'SAE top_k must be <= feature_count')
    require(type(probe['dead_feature_window']) is int and probe['dead_feature_window']>0 and 0<=probe['dead_feature_fraction_threshold']<=1,'invalid SAE alarm window/threshold')
    if probe['enabled'] and probe['kind']=='trained_topk':require(probe['weights_path']!='none' and pathlib.Path(probe['weights_path']).is_file() and len(points)==1,'trained Top-K probe needs one tap and a valid checkpoint; use native registration for per-tap checkpoints')
    require(type(config['data']['slice_documents']) is int and config['data']['slice_documents']>=2,'slice_documents must be >=2')
    errors.extend(validate_new(config))
    return config,errors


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
    require(t['precision']=='fp32' and c['model']['residual']=='standard','unsupported precision/residual reference')
    require(c['meta']['schema_version']==1 and c['meta']['profile'] in ('production_open','tiny_reference'),'invalid schema/profile')
    for key in ['steps','batch_size','eval_every','flush_every']:require(type(t[key]) is int and t[key]>0,'invalid training.'+key)
    require(type(t['seed']) is int and 0<=t['seed']<2**32 and 0<=t['warmup_steps']<=t['steps'] and t['gradient_clip']>0,'invalid seed/warmup/clipping')
    require(c['model']['norm_type']=='rmsnorm' and c['model']['norm_position']=='pre' and c['model']['norm_gain'] is True,'invalid normalization contract')
    require(a['type']=='gqa' and a['dropout']==0 and a['bias'] is False and a['rope_theta']>1,'invalid attention reference')
    require(m['type'] in ('standard','latent') and m['activation']=='swiglu' and m['router_score_function']=='softmax','invalid MoE reference')
    require(m['output_scale']>0 and m['aux_coefficient']>=0 and m['router_z_coefficient']>=0,'invalid MoE scale/loss coefficient')
    require(out['loss_chunk_tokens']>0 and out['logit_z_coefficient']>=0,'invalid loss chunk/coefficient')
    require(opt['embedding_weight_decay']==opt['ke2_wd'],'embedding decay alias mismatch')
    for algorithm in ['adamw','muon']:require(opt[algorithm]['learning_rate']>0 and opt[algorithm]['weight_decay']>=0,'invalid optimizer rate/decay')
    require(0<=opt['adamw']['beta1']<1 and 0<=opt['adamw']['beta2']<1 and 0<=opt['muon']['momentum']<1 and opt['muon']['ns_steps']>0,'invalid optimizer moments/iterations')
    distributed=c['distributed'];require(distributed['moe_sharding_strategy']=='expert_data_parallel','invalid expert sharding contract')
    if distributed['zero_stage'] is not None:
        require(distributed['zero_stage'] in (0,3),'invalid ZeRO stage')
        if distributed['zero_stage']==3:require(distributed['keep_router_in_fp32_under_zero'] is True and distributed['zero3_shard_dense_params'] is True,'ZeRO-3 requires FP32 router pinning and dense sharding')
        if distributed['zero_stage']==0:require(distributed['overlap_comm'] is False,'deterministic stage 0 disables overlap')

    require(0<c['model']['norm_eps']<=0.001 and 0<opt['adamw']['eps']<=0.001 and 0<opt['muon']['eps']<=0.001,'invalid numerical epsilon')
    require(c['embedding']['type']=='kronecker' and opt['policy'] in ('adamw','muon_adamw'),'unsupported embedding/optimizer')
    def finite(obj):
        if isinstance(obj,dict):return all(finite(v) for v in obj.values())
        if isinstance(obj,list):return all(finite(v) for v in obj)
        return not isinstance(obj,float) or math.isfinite(obj)
    require(finite(c),'nonfinite config value')
    labels=cur['domain_labels'];require(isinstance(labels,list) and len(labels)>0 and len(labels)==len(set(labels)) and all(isinstance(x,str) and x for x in labels),'slice labels must be distinct nonempty strings')
    require(0<=cur['min_domain_weight']<1/len(labels),'invalid minimum domain weight')
    require(cur['online_weight_lr']>0 and len(cur['reference_losses'])==len(labels),'invalid excess-loss reference dimensions/rate')
    stages=[cur[name] for name in ['stage_1_warmup','stage_2_main','stage_3_anneal']]
    for stage in stages:
        require(stage['step_fraction']>0 and stage['rope_theta']>1 and stage['moe_aux_loss_coeff']>=0,'invalid stage fractions/theta/aux')
        if stage['seq_len'] is not None:require(type(stage['seq_len']) is int and stage['seq_len']>0,'invalid stage length')
    require([stage['rope_theta'] for stage in stages]==sorted(stage['rope_theta'] for stage in stages),'stage theta must be non-decreasing')
    require([stage['moe_aux_loss_coeff'] for stage in stages]==sorted((stage['moe_aux_loss_coeff'] for stage in stages),reverse=True),'stage auxiliary coefficients must anneal')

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
    if t['lr_schedule']=='wsd':require(t['warmup_steps']<=math.ceil(cur['stage_1_warmup']['step_fraction']*t['steps']),'WSD warmup must end within stage 1')
    require(type(t['checkpoint_every']) is int and t['checkpoint_every']>=0,'invalid checkpoint cadence')
    return errors

def main():
    p=argparse.ArgumentParser();p.add_argument('config',nargs='?',default=ROOT/'configs/config_v0.yaml');p.add_argument('--override');p.add_argument('--resolved-out');p.add_argument('--allow-open-production-sizes',action='store_true');args=p.parse_args()
    try:c,errors=load_config(args.config,args.override,args.allow_open_production_sizes)
    except (ValueError,TypeError,KeyError,OSError,yaml.YAMLError,ZeroDivisionError) as exc:errors=['CONFIG_ERROR: '+str(exc)];c=None
    for err in errors:print(err)
    if args.allow_open_production_sizes:
        pending=[row['setting'] for row in audit_text(pathlib.Path(args.config).read_text()) if 'MISSING_VALUE' in row['issues']]
        print(f'G7 schema/source handoff: {len(pending)} pending size fields; dimension checks deferred, NOT a runnable config')
    print(f'{len(errors)} errors')
    if not errors and args.resolved_out:pathlib.Path(args.resolved_out).write_text(json.dumps(c,indent=2),encoding='utf8')
    return int(bool(errors))
if __name__=='__main__':sys.exit(main())
