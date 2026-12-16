import pathlib
p=pathlib.Path('outputs/team5-week1-audited-v2/teams/05-architecture/harness/check_config.py');s=p.read_text(encoding='utf8')
s=s.replace("('fixed_smoke_fixture','jsonl')", "('deterministic_slice','full')").replace("=='raw_utf8_bytes'","=='exact_scored_token_bytes'")
s=s.replace('    return config,errors\n\ndef main():', '''    d=config['distributed'];cur=config['data_curriculum'];xai=config['explainability']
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
    require(type(xai['tap_every_steps']) is int and xai['tap_every_steps']>0,'tap_every_steps must be positive')
    points=xai['sae_tap_points'];require(isinstance(points,list) and len(points)==len(set(points)) and set(points)<= {'resid_mid','mlp_out','moe_router_logits'},'unknown/duplicate SAE tap point')
    probe=xai['sae_probe'];require(type(probe['enabled']) is bool,'sae_probe.enabled must be boolean')
    require(probe['kind'] in ('random_topk_reference','trained_topk'),'unsupported native SAE probe kind')
    require(type(probe['feature_count']) is int and type(probe['top_k']) is int and 0<probe['top_k']<=probe['feature_count'],'SAE top_k must be <= feature_count')
    require(type(probe['dead_feature_window']) is int and probe['dead_feature_window']>0 and 0<=probe['dead_feature_fraction_threshold']<=1,'invalid SAE alarm window/threshold')
    if probe['enabled'] and probe['kind']=='trained_topk':require(probe['weights_path']!='none' and pathlib.Path(probe['weights_path']).is_file() and len(points)==1,'trained Top-K probe needs one tap and a valid checkpoint; use native registration for per-tap checkpoints')
    require(type(config['data']['slice_documents']) is int and config['data']['slice_documents']>=2,'slice_documents must be >=2')
    return config,errors

def main():''')
p.write_text(s,encoding='utf8')
