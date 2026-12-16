import pathlib
p=pathlib.Path('outputs/team5-week1-audited-v3/teams/05-architecture/harness/check_config.py');s=p.read_text(encoding='utf8');needle="    require(t['precision']=='fp32' and c['model']['residual']=='standard','unsupported precision/residual reference')"
replacement=needle+'''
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
    for stage in stages:
        require(stage['step_fraction']>0 and stage['rope_theta']>1 and stage['moe_aux_loss_coeff']>=0,'invalid stage fractions/theta/aux')
        if stage['seq_len'] is not None:require(type(stage['seq_len']) is int and stage['seq_len']>0,'invalid stage length')
    require([stage['rope_theta'] for stage in stages]==sorted(stage['rope_theta'] for stage in stages),'stage theta must be non-decreasing')
    require([stage['moe_aux_loss_coeff'] for stage in stages]==sorted((stage['moe_aux_loss_coeff'] for stage in stages),reverse=True),'stage auxiliary coefficients must anneal')
'''
# stages is declared later, so move the stage-only checks after its declaration.
first,stagepart=replacement.split('    for stage in stages:')
s=s.replace(needle,first)
s=s.replace("    stages=[cur[name] for name in ['stage_1_warmup','stage_2_main','stage_3_anneal']]", "    stages=[cur[name] for name in ['stage_1_warmup','stage_2_main','stage_3_anneal']]\n    for stage in stages:"+stagepart)
p.write_text(s,encoding='utf8')
