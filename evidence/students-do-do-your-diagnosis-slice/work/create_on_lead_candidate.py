from pathlib import Path
import shutil,hashlib,yaml,json
old=Path('outputs/g5-week2-harness/teams/05-architecture')
root=Path('outputs/g5-week2-harness-on-lead');team=root/'teams/05-architecture'
if root.exists():raise SystemExit('New candidate folder already exists; inspect before replacing')
# Preserve the lead snapshot as context, then add only our native implementation.
for rel in ['README.md','configs/config_v0.yaml','configs/arms','configs/small','harness/train.py','harness/check_config.py','experiments']:
 src=old/rel;dest=team/rel
 if src.is_dir():shutil.copytree(src,dest,ignore=shutil.ignore_patterns('__pycache__'))
 else:dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest)
for rel in ['harness/week2','tests']:
 shutil.copytree(old/rel,team/rel,ignore=shutil.ignore_patterns('__pycache__'))
for rel in ['harness/train_week2.py','harness/check_week2.py','harness/requirements-week2.txt','harness/prepare_week2_data.py','harness/verify_week2_data.py']:
 shutil.copy2(old/rel,team/rel)
for rel in ['configs/week2','docs','results/harness_on_lead']:(team/rel).mkdir(parents=True,exist_ok=True)
for name in ['smoke_resolution.yaml','tied_ke_resolution.yaml','open_choices.json']:shutil.copy2(old/'configs/week2'/name,team/'configs/week2'/name)
plan=team/'experiments/plan_v1.md';plan_sha=hashlib.sha256(plan.read_bytes()).hexdigest()
runtime={'contract':{'lead_snapshot':'5730f972c614619206359937c9befbacb3cb4af6','plan_sha256':plan_sha},'model':{'embedding':'g4_raw_ke','activation':'swiglu','position':'rope','rope_theta':None,'rotary_fraction':1.0,'norm_eps':None,'head_mode':'projected_ke2_tied','tie_embeddings':True,'head_weight_chunk_size':512,'reversible':None,'mtp':None,'mtp_weight':None,'attn_impl':'eager','ce_impl':'torch','moe':{'bias':None,'dispatch':'loop','bias_gamma':0.0}},'optim':{'betas':[0.9,0.999],'eps':1e-8,'schedule':'constant'},'run':{'micro_batch_size':1,'eval_every_steps':50,'compile':False,'flush_every_steps':10},'approval':{'status':'pending','reference':None},'evaluation':{'boundary_policy':'bos_then_all_text_tokens_document_isolated','approved':False},'budgets':{'T1':{'steps':245,'max_time_min':30},'T2':{'steps':1221,'max_time_min':90},'T3':{'steps':1221,'max_time_min':120}}}
text=yaml.safe_dump(runtime,sort_keys=False)
(team/'configs/week2/runtime.yaml').write_text('\n'.join(line+'  # source: G5 harness runtime contract; budgets from plan_v1.md 5730f97; dimensions come only from configs/arms' for line in text.splitlines())+'\n',encoding='utf8')
(root/'BASELINE.json').write_text(json.dumps({'lead_snapshot':'5730f972c614619206359937c9befbacb3cb4af6','plan_sha256':plan_sha,'merge_status':'PR #180 merge not verified; recheck actual merged main before PR'},indent=2),encoding='utf8')
print(root.resolve())
