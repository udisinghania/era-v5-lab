import pathlib,shutil,json,hashlib
B=pathlib.Path.cwd();S=B/'outputs/team5-architecture-sandbox-2026-10-25';R=B/'outputs/team5-config-playground-v2'
R.mkdir(exist_ok=False)
for d in ['harness','configs','tests','reports','runs']:(R/d).mkdir()
shutil.copytree(S/'harness',R/'harness',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
(R/'reports/previous_experiment_before.json').write_text(json.dumps({str(p.relative_to(S)):hashlib.sha256(p.read_bytes()).hexdigest() for p in S.rglob('*') if p.is_file() and '__pycache__' not in p.parts},indent=2))
c=json.loads((S/'configs/config.json').read_text());c['_sources']['G6_INSTRUCTOR']={'authority':'Instructor clarification supplied by user, 25 Oct 2026','reference':'This chat: Brahmic; KE v1; GQA; 1 shared + top-2/8; Muon internal 2D matrices, AdamW embedding/head/norm/bias; retain gains; midpoint contract open. FP64 reference, dtype-specific errors; block/step 5 percent, internals report only, communication/checkpoint timing.'}
c['_sources']['MUON']={'authority':'Primary implementation/API, mechanism source only','reference':'https://docs.pytorch.org/docs/2.9/generated/torch.optim.Muon.html','implementation':'Own FP32 reference for installed torch 2.5.1; explicit original shape scaling; not native torch Muon.'}
def val(v,ids,reason):return {'default':v,'source':{'ids':ids.split(),'reason':reason}}
c['experiment']['name']=val('normal_moe_mixed_optimizer','TEAM5','V2 isolated playground; previous experiment preserved.')
# Optimizer settings have one source of truth, in nested optimizer sections.
old=c['training']
adam={k:old.pop(k) for k in ['learning_rate','beta1','beta2','eps','weight_decay']}
old.pop('optimizer');old.pop('weight_decay_exclude')
c['optimizer']={'policy':val('muon_adamw','G6_INSTRUCTOR','Internal 2D matrices use Muon; embedding/head/all other parameters AdamW.'),'adamw':adam,'muon':{}}
for k,v in [('learning_rate',0.002),('momentum',0.95),('nesterov',True),('ns_steps',5),('eps',1e-7),('weight_decay',0.0),('ns_dtype','fp32'),('shape_scaling','original')]:c['optimizer']['muon'][k]=val(v,'MUON TEAM5','Explicit reference choice; numeric defaults are not prescribed by instructor. Peak rate is a conservative smoke-test hypothesis.')
c['optimizer']['adamw']['exclude_from_decay']=val(['norm','bias'],'S11 TEAM5','Retain gains, with no decay on norm scales/biases.')
for key in ['embedding','heads','kv_heads','shared_experts','norm_position']:c['model'][key]['source']['ids'].append('G6_INSTRUCTOR')
for k,v in [('moe_type','standard'),('latent_dim',96),('experts',8),('top_k',2),('shared_experts',1)]:c['model'][k]=val(v,'G6_INSTRUCTOR TEAM5','G6 small benchmark topology; toy width is ours, not final production sizing.')
c['model']['residual_type']=val('standard','TEAM5','Runnable ordinary residual control while midpoint equations remain open.')
c['model']['reversible_backward']=val('autograd','TEAM5','Ordinary residual control; reconstruction option applies only to additive coupling.')
c['model']['norm_gain']=val(True,'G6_INSTRUCTOR','Keep trainable normalization gains.')
c['training']['schedule_base_learning_rate']=val(0.0003,'TEAM5','Schedule factor reference; both optimizers multiply their own peak LR by the same factor.')
# Keep planned benchmark/correctness policy outside executable configuration: no pretend timers/tests.
contract={
 '_sources':c['_sources'],
 'architecture':{k:val(v,'G6_INSTRUCTOR','Instructor accepted benchmark direction; exact unresolved choices remain null.') for k,v in [('tokenizer','BrahmicTokenizer-131K'),('embedding','kronecker_v1'),('attention','gqa'),('routed_experts',8),('top_k',2),('shared_experts',1),('normalization_position','pre_norm'),('normalization_type',None),('norm_gain',True),('reversibility','midpoint'),('midpoint_equations',None)]},
 'correctness':{k:val(v,'G6_INSTRUCTOR','Policy for G6 independent reference suite, not implemented by declaring this field.') for k,v in [('reference_dtype','fp64'),('compare_outputs',True),('compare_gradients',True),('fp32_relative_tolerance',1e-5),('bf16_relative_tolerance',1e-2),('fp8_relative_tolerance',None),('relative_error_definition',None)]},
 'timing':{k:val(v,'G6_INSTRUCTOR','Handoff contract for G6; no claim that this playground implements perfkit.') for k,v in [('repeatability_fraction',0.05),('apply_to',['whole_step','data_loading','forward','backward','optimizer','whole_blocks']),('report_internals',True),('apply_to_internals',False),('report_all_to_all',True),('report_checkpoint_save',True),('all_to_all_status','not_exercised_without_expert_parallelism'),('warmup_steps',None),('timed_steps',None),('repeats',None),('repeatability_formula',None),('checkpoint_in_step_total',None)]}}
(R/'benchmark_contract.json').write_text(json.dumps(contract,indent=2)+'\n')
def save(n,obj):(R/'configs'/n).write_text(json.dumps(obj,indent=2)+'\n')
save('config.json',c)
b=json.loads(json.dumps(c));b['optimizer']['policy']=val('adamw','TEAM5','Matched architecture AdamW-only control.');b['experiment']['name']=val('normal_moe_adamw','TEAM5','Change only optimizer policy.');save('normal_adamw.json',b)
b=json.loads(json.dumps(c));b['model']['moe_type']=val('latent','LATENT TEAM5','Change only expert space, keeping 8/top2 topology; NOT iso-cost.');b['model']['latent_dim']=val(48,'LATENT TEAM5','Half-width latent experts.');b['experiment']['name']=val('latent_moe_mixed_optimizer','TEAM5','Expert-space ablation.');save('latent_muon_adamw.json',b)
b=json.loads(json.dumps(c));b['model']['residual_type']=val('reversible','S13 REV TEAM5','Additive coupling, NOT midpoint.');b['model']['reversible_backward']=val('reconstruct','S13 REV TEAM5','Tested additive reconstruction implementation.');b['experiment']['name']=val('additive_reversible_normal_moe','TEAM5','Alternative residual mechanism, not instructor midpoint.');save('additive_reversible.json',b)
print(R)
