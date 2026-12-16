import pathlib,json,hashlib,math
B=pathlib.Path.cwd();R=B/'outputs/team5-session15-review';R.mkdir(exist_ok=True)
P=pathlib.Path('C:/Users/udisi/Downloads/session 15.pdf');s15=dict(authority='Session15 course direction or case study as specified by each field',reference=str(P),sha256=hashlib.sha256(P.read_bytes()).hexdigest(),pdf_pages=[15,16,17,24,27,28,35,36,37,42,43])
base=json.loads((B/'outputs/team5-v5-decision-review/config.json').read_text());base['_sources']['S15']=s15;base['_meta'].update(schema_version=4,purpose='Session8-15 architecture/stability design; no executable features implied.')
def f(v,why,status='course_direction',impl='not_implemented',ids=['S15']):return dict(default=v,source=dict(ids=ids,reason=why),decision_status=status,implementation=impl)
base['training']['gradient_clip_threshold']=f(1.0,'Session15 p42 proposes1.0; supersedes earlier open course clue, not a retuned result from our50-step runs.','course_direction','supported_v2')
base['optimizer']['embedding_decay']=f(0.0,'Session15 p42 proposes no embedding decay; map Kronecker projection to input group explicitly. V2 needs an independent embedding group.','course_direction','partially_supported')
base['attention']['qk_norm']=f(True,'Normalize Q and K in every attention layer, per p42.')
base['attention']['qk_norm_kind']=f('rmsnorm','Proposed small-model implementation; course does not prescribe this exact variant.','reference_hypothesis',ids=['S15','TEAM5'])
base['attention']['qk_norm_placement']=f('before_rope','Team5 implementation hypothesis to validate; normalization axes/gains and RoPE order must be explicit.','reference_hypothesis',ids=['S15','TEAM5'])
base['loss']['logit_stability_method']=f('z_loss','Output z-loss is a Session15 direction; keep next-token CE separately reported.')
base['loss']['z_loss_coefficient']=f(0.0001,'p10 gives a reference coefficient; use only as a provisional ablation starting value, not a final V5 constant.','reference_hypothesis')
base['loss']['z_loss_reduction']=f('valid_token_mean_logsumexp_squared','Proposed exact definition: mean(logsumexp(logits)^2) over valid targets; separate term, not subtracting mean logits.','reference_hypothesis',ids=['S15','TEAM5'])
base['loss']['router_z_loss_coefficient']=f(None,'Router z-loss is distinct from OUTPUT z-loss and balance loss; choose separately.','open')
base['moe']['expert_activation_limit']=f(None,'SwiGLU clipping in a reference case is not a general V5 default; exact function/threshold needs ablation.','open')
base['freezing']={
 'phase_policy':f(None,'Which modules freeze and when remains open, p43.','open'),
 'optimizer_trainable_only':f(True,'Build groups only from requires_grad weights; stale gradients/state must be handled on phase changes.','course_direction','supported_v2'),
 'zero_gradient_metrics_by_role':f(True,'Log by body/router/expert/input/head/MTP; distinguish None from exact-zero gradients.'),
 'frozen_hash_at_checkpoints':f(True,'Compare frozen tensor hashes with baseline; inactive when nothing is frozen.'),
 'rewarm_after_unfreeze_or_merge':f(True,'Rewarm policy after transition; exact steps remain open.'),
 'transition_warmup_steps':f(None,'Do not blindly copy historical50-100-step examples.','open')}
base['recovery']={
 'checkpoint_interval_steps':f(None,'Choose from measured save time and observed job failure/eviction rate; p43 leaves open.','open'),
 'keep_good_checkpoints':f(None,'Retain more than one; choose actual count with G7.','open'),
 'strict_state_load':f(True,'Reject missing/unexpected/shape-mismatched weights; finite loss and parameter count are insufficient.'),
 'save_complete_training_state':f(True,'Proposal: weights, BOTH optimizers, schedule, RNGs, data position, config/source hashes; G7 integration.','reference_hypothesis',ids=['S15','TEAM5']),
 'same_batch_replay':f(True,'Debug with identical batch and model state; preserve data/step fingerprints.'),
 'alert_owner':f(None,'Lab assigns who responds and on what schedule.','open')}
base['monitoring']={
 'scalars_every_steps':f(1,'Course table logs run-level scalars every step.'),
 'layers_every_steps':f(10,'Course table logs per-layer diagnostics/routing every10steps.'),
 'expert_heatmap_every_steps':f(100,'Production candidate; tiny50-step tests need a separately labeled denser override.'),
 'flush_every_steps':f(10,'G8 flush interval; recording and flushing are different cadences.','benchmark_direction','supported_v2',ids=['G6_INSTRUCTOR','TEAM5']),
 'rollup_steps':f([10,100,1000,10000],'Store min,max,first,last,mean with boundaries/extremum step indices.'),
 'rollup_statistics':f(['min','max','first','last','mean'],'Preserve spikes; means alone hide them.'),
 'store':f('clickhouse','G8 course direction; local harness still writes JSONL.'),
 'team_dashboard':f('private_grafana','G8 integration, not an implemented service here.'),
 'public_dashboard':f('read_only_rollups','Separate public view; no raw private run/data records.'),
 'alert_baseline_recalibration':f('phase_aware','Team5 proposal: treat warmup/curriculum/freeze transitions explicitly; retain event markers.','reference_hypothesis',ids=['S15','TEAM5'])}
(R/'config_design_v4.json').write_text(json.dumps(base,indent=2)+'\n',encoding='utf-8')
# Metrics are contracts/proposals. No claim of logger implementation.
metrics=[]
def metric(name,scope,definition,every=1,owner='G5/G8',status='proposed',pages=[35,37],notes=''):
 metrics.append(dict(name=name,scope=scope,definition=definition,record_every_steps=every,owner=owner,implementation_status=status,source=dict(ids=['S15','TEAM5'],pdf_pages=pages,reason='Course metric name/direction; exact formula/cadence/aggregation is our explicit proposal.'),notes=notes))
metric('loss_ntp','run','sum next-token CE / number of valid prediction targets',status='present_v2')
metric('loss_output_z','run','mean_valid(logsumexp(vocabulary logits)^2) before multiplying its coefficient',notes='Not router z-loss or balancing loss.')
metric('loss_router_balance','run/layer','Report exact implemented balance objective and coefficient, separately',status='partial_v2',notes='Current reference objective differs from desired bias+sequence loss.')
metric('loss_mtp','run','Future predictor objective; report each predictor and weighted contribution',status='not_applicable_until_mtp')
metric('validation_loss_ntp','fixed_split/domain/language','Token-weighted CE on versioned held-out text; fixed strata and counts',every=10,status='partial_v2',notes='V2 has fixed32windows, not full stratified evaluation.')
metric('gradient_norm_pre_clip','run','L2 norm across all TRAINABLE gradients before one global clip',status='present_v2')
metric('clip_fraction','run/window','Number of clipped optimizer steps / observed optimizer steps',status='derivable_v2')
metric('effective_learning_rate','optimizer/role','Actual scheduled rate for Muon/body, AdamW input/head/norm roles',status='partial_v2')
metric('update_weight_ratio','layer/role','L2(actual parameter change) / max(L2(pre-update parameter),eps); aggregate squared sums across shards',every=10,status='partial_v2',notes='V2 reports per parameter; do not average ratios to get a layer ratio.')
metric('attention_logit_max','layer/head','Maximum PRE-softmax scaled QK logit over valid causal pairs; record norm/clip stage',every=10,notes='Do not allocate full long-context attention matrix solely to log this; kernel hooks or diagnostic samples.')
metric('input_activation_rms','input/layer','RMS of post-Kronecker-projection activation on valid tokens',every=10,notes='Team5 diagnostic for embedding scale; do not blindly copy learned-table initialization.')
metric('router_maxvio','layer','After summing routed assignment counts globally: (max(count)-mean(count))/mean(count)',every=10,pages=[5,16],notes='Exclude shared experts; empty denominator => N/A.')
metric('router_dead_fraction','layer/window','Fraction of routed experts with zero assignments over stated window',every=10,pages=[16,36],notes='Tiny batch zeros are expected; avoid interpreting a single step as persistent death.')
metric('router_entropy','layer','Mean_valid(-sum_e q_e log(q_e)); q is unbiased positive score normalized over ALL experts',every=10,pages=[16],notes='Also report H/log(E); require E>1. Define score transformation.')
metric('router_intervention_slot_fraction','layer','Mean_valid(1 - size(intrinsic_topk intersect selected_topk)/k)',every=10,pages=[15,16],notes='Proposed slot replacement definition; agree with G6/G8. Without selection bias mark N/A, not proven healthy.')
metric('router_intervention_token_fraction','layer','Fraction of valid tokens whose intrinsic/selected expert SETS differ',every=10,pages=[15,16],notes='Different from slot replacement; do not call both the same metric.')
metric('router_intrinsic_topk_mass','layer','Mean_valid(sum(q_e for intrinsic unbiased top-k experts))',every=10,pages=[15,16])
metric('router_selected_topk_mass','layer','Mean_valid(sum(q_e for actually selected experts))',every=10,pages=[15,16],notes='Use UNBIASED q; post-selection renormalization would erase the diagnostic.')
metric('router_selected_intrinsic_mass_ratio','layer','selected_mass / intrinsic_mass with stated epsilon',every=10,pages=[15,16],notes='Team5 derived diagnostic; no universal alarm threshold yet.')
metric('expert_assignment_counts','layer/expert','Valid token assignments summed globally; sum over experts = valid_tokens*k',every=100,status='present_v2',notes='V2 logs every step; production proposal reduces heatmap cadence. Shared experts separate.')
metric('zero_gradient_fraction','role/layer','Count exact-zero gradient ELEMENTS / elements with gradients; report missing gradients separately',pages=[27],notes='Sparse unused experts can legitimately have zero gradients.')
metric('missing_gradient_parameter_count','role','Trainable parameters with grad is None after backward',pages=[27],notes='Treat unused branches according to explicit execution policy.')
metric('frozen_gradient_violation_count','role','Frozen parameters with unexpected gradients',pages=[24,27],status='not_applicable_without_freezing')
metric('frozen_hash_changed','role/checkpoint','Baseline frozen-weight digest differs from checkpoint digest',every='checkpoint',pages=[28],status='not_applicable_without_freezing')
metric('observed_data_token_fraction','domain/language/window','Actual valid-target token count per stratum / total, versus planned mix',pages=[32],notes='Compare tokens with tokens, not document fractions.')
metric('tokens_per_second','run/rank','Global contributing tokens / maximum rank optimizer-step duration',owner='G6/G8',status='present_v2')
metric('step_time_parts','rank/component','Data/forward/backward/clip/Muon/AdamW/communication durations with agreed CUDA protocol',owner='G6/G8',status='not_implemented',notes='G6 owns timers; avoid summing nested overlapping intervals.')
metric('memory_peak_allocated','rank','CUDA peak allocated bytes in stated interval',owner='G6/G8',status='present_v2')
metric('mfu','run','Hardware- and architecture-specific useful FLOPs / elapsed-time peak capacity',owner='G6/G8',notes='Need agreed sparse active compute and recomputation accounting.')
metric('communication_fraction','run/rank','Agreed exposed communication critical-path time / step duration',owner='G6/G8',notes='Raw overlapping collective durations cannot simply be summed into a step fraction.')
metric('checkpoint_save_seconds','checkpoint','Measured wall duration plus blocking/async semantics and success/checksum',every='checkpoint',owner='G7/G6/G8')
metric('gpu_health','rank/node','Temperature, Xid/ECC events and collective/heartbeat status',owner='G7/G8',pages=[29,36])
alerts=[
 dict(name='nonfinite',trigger='any nonfinite loss/gradient',action='stop immediately',source_pages=[36,42]),
 dict(name='rolling_spike',trigger='>=7 sigma versus previous1000 observations',min_history=1000,action='page/replay protocol',source_pages=[17,36]),
 dict(name='ema_gradient_spike',trigger='z>2.5',ema_alpha=0.97,action='warn',source_pages=[17,36],note='Baseline initialization, variance floor and readiness need agreement; evaluate before updating baseline.'),
 dict(name='attention_logit',trigger='max>100',action='warn',source_pages=[36],note='Course starting value, depends on metric stage/attention kind.'),
 dict(name='imbalance',trigger='MaxVio>1 for1000steps',action='warn',source_pages=[36]),
 dict(name='dead_expert',trigger='dead fraction>0 for1000steps',action='warn',source_pages=[36],note='Require adequate assignment volume and precise observation window.'),
 dict(name='intervention',trigger='intervention>0.9',action='warn',source_pages=[36],note='Course limit, but exact token-versus-slot definition must first be agreed; N/A without bias.'),
 dict(name='zero_gradient_rise',trigger='sudden rise relative to phase baseline',action='warn',source_pages=[36],note='No numeric threshold specified.'),
 dict(name='frozen_mutation',trigger='any changed frozen-weight hash',action='stop',source_pages=[36]),
 dict(name='throughput_drop',trigger='>10percent drop for100steps',action='warn',source_pages=[36],note='Baseline must exclude evaluation/checkpoint/intentional sequence changes or label them.'),
 dict(name='hardware_fault',trigger='Xid79/94/95 or ECC error',action='G7 page/quarantine protocol',source_pages=[36],note='Contract, not permission for our logger to remove nodes.')]
obj=dict(kind='METRIC_AND_ALERT_CONTRACT_NOT_IMPLEMENTED_LOGGER',sources={'S15':s15,'TEAM5':dict(authority='Team5 explicit proposal',reference='This review,25Oct2026')},readiness='All course thresholds are provisional;1000-step detectors cannot be validated by50-step training.',record_vs_flush='Record scalar observations every step; flush buffered records every10steps.',metrics=metrics,alerts=alerts,rollups=dict(bucket_steps=[10,100,1000,10000],fields=['min','max','first','last','mean'],extra_proposal=['valid_count','extrema_step_indices','window_bounds']),owners=dict(G5='Define model signals, semantics and architecture hooks',G6='Correct kernels, timing and MFU',G7='Checkpoint/replay/health/restart',G8='Storage, alerts, dashboards and retention'))
(R/'metrics_proposal.json').write_text(json.dumps(obj,indent=2)+'\n',encoding='utf-8')
# Analytic counts for concrete provisional total-100M proxy, not production guesses.
def count(d,L,h,kv,f,E,k,z,shared=1,qknorm=True):
 hd=d//h;parts=dict(kronecker=8192*d,head=131072*d,attention=L*(2*d*d+2*d*kv*hd+d*h),norms=(2*L+1)*d,qk_norms=L*2*hd if qknorm else 0,routed=L*E*3*z*f,shared=L*shared*3*d*f,router=L*d*E,latent_projections=L*2*d*z if z!=d else 0)
 return dict(total=sum(parts.values()),parts=parts,active_routed_matrix_parameters_per_token=L*k*3*z*f)
proxies={}
for name,E,k,z in [('normal',8,2,384),('latent_same_topology',8,2,192),('latent_matched_leading_routed_terms',16,4,192)]:
 proxies[name]=dict(status='ANALYTIC_PROPOSAL_NOT_IMPLEMENTED_NOT_TRAINED',dimensions=dict(hidden_size=384,layers=8,heads=6,kv_heads=2,expert_intermediate=512,experts=E,top_k=k,latent_dim=z,shared_experts=1,initial_context=256,later_context=512),estimate=count(384,8,6,2,512,E,k,z))
(R/'proxy_size_proposals.json').write_text(json.dumps(proxies,indent=2)+'\n')
print('Metrics:',len(metrics));print('Proposed proxy counts:',{k:v['estimate']['total'] for k,v in proxies.items()})
