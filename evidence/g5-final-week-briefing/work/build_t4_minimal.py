import ast,json,zipfile
from pathlib import Path
R=Path.cwd(); O=R/'outputs'
with zipfile.ZipFile(O/'g5-growth-kaggle.zip') as z:
 s=z.read('g5-growth/teams/05-architecture/harness/week2/growth_study.py').decode()
s=s.replace("dtype='bf16'))","dtype='fp32' if plan['mode']=='engineering' else 'bf16'))")
assets={'teams/05-architecture/harness/week2/growth_study.py':s}
with zipfile.ZipFile(O/'g5-growth-kaggle.zip') as z:
 trainer=z.read('g5-growth/teams/05-architecture/harness/train_week2.py').decode()
trainer=trainer.replace('if not rows and not args.prepare_only and initial_evaluation:', 'if not rows and not args.prepare_only and initial_evaluation and not args.smoke:')
trainer=trainer.replace('"gpu_alloc_gb": (', '"t4_peak_gpu_gib": torch.cuda.max_memory_allocated()/1024**3 if device.type == "cuda" else 0.0,\n                "gpu_alloc_gb": (')
assets['teams/05-architecture/harness/train_week2.py']=trainer
for name,text in assets.items():ast.parse(text)

for rel in ['teams/05-architecture/experiments/plan_v1.md','teams/08-monitoring/metrics_logger/g5_adapter.py','teams/08-monitoring/metrics_logger/metrics_writer.py']:
 assets[rel]=(R/'work/growth-scientific-launcher'/rel).read_text(encoding='utf8')
def c(s):
 ast.parse(s);return dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=s.splitlines(True))
def m(s):return dict(cell_type='markdown',metadata={},source=[s])
cells=[m('# G5 T4 ×2 — bounded FP32 sizing and resume checks\nSelect GPU T4 ×2. Attach the existing g5-growth-kaggle dataset. This notebook runs 8 source updates per seed plus an uninterrupted replay. These are engineering checks, not a 100M-token experiment. Longer pilots are not included in this version.'),c((O/'kaggle_bootstrap.py').read_text()),c('''import shutil,json,os,sys,subprocess
T4_ROOT=Path('/kaggle/working/g5-growth-t4')
if not T4_ROOT.exists():shutil.copytree(ROOT,T4_ROOT)
ROOT=T4_ROOT
FILES='''+repr(assets)+'''
FROZEN=ROOT/'t4-state/frozen/frozen-study.json'
for name,content in FILES.items():
 p=ROOT/name;p.parent.mkdir(parents=True,exist_ok=True)
 if FROZEN.exists() and p.exists() and p.read_text()!=content:raise RuntimeError('Frozen code changed; preserve the original study.')
 p.write_text(content,encoding='utf8')
os.chdir(ROOT)
import torch
assert torch.cuda.device_count()>=2,'Select GPU T4 ×2.'
print([torch.cuda.get_device_name(i) for i in range(2)])
H=ROOT/'teams/05-architecture/harness'
def run(*args):subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,check=True)
if not FROZEN.exists():
 plan=json.loads((ROOT/'study-plan.json').read_text())
 plan.update(study_id='g5-t4-sizing-v1',mode='engineering',batch_size=2,micro_batch_size=1)
 plan['stages']=plan['stages'][:1]
 plan['stages'][0]['tokens']=1
 plan['protocol'].update(device='cuda',initial_dense_evaluation=False)
 # Freeze exactly eight native batches, with identical source schedule in replay.
 sys.path.insert(0,str(H))
 from week2.growth_study import advance_budget,initial_sampler
 import numpy as np
 declaration=json.loads((ROOT/plan['inputs']['train']).read_text())
 cache=ROOT/plan['inputs']['train'];cache=cache.parent/declaration['cache_directory']
 rows=np.memmap(cache/'windows.bin',mode='r',dtype=[('start','<u8'),('length','<u4'),('previous','<u4'),('slice','u1')])
 # One shared token minimum cannot guarantee eight steps for both seeds.
 # Freeze a ten-step-bounded minimum, then stop/resume at steps 2 and 4.
 plan['stages'][0]['tokens']=1
 (ROOT/'t4-plan.json').write_text(json.dumps(plan))
 run(H/'launch_growth_study.py','freeze','--plan',ROOT/'t4-plan.json','--out',FROZEN.parent)
 print('Frozen bounded engineering study.')
''')]
# Use native smoke trainer directly for a fixed eight-step schedule, retaining the frozen input/config pins.
cells.append(c('''study=json.loads(FROZEN.read_text())
# The generated arms inherit the exact native model and explicitly select FP32.
# Direct smoke runs retain an 8-step schedule; their outputs are never quality eligible.
def pair(label,steps,resume_label=None):
 jobs=[]
 for gpu,seed in enumerate((1234,1235)):
  stage=next(s for s in study['payload']['stages'] if s['seed']==seed)
  folder=ROOT/'t4-state'/label/str(seed);folder.mkdir(parents=True,exist_ok=True)
  inputs=study['payload']['inputs']
  cmd=[sys.executable,str(H/'train_week2.py'),'--config',stage['arm']['path'],'--runtime',study['payload']['runtime']['path'],
       '--tokenizer',inputs['tokenizer']['path'],'--byte-table',inputs['byte_table']['path'],
       '--train-data',inputs['train']['path'],'--heldout-data',inputs['heldout']['path'],
       '--heldout-sources',inputs['heldout_sources']['path'],'--tokenizer-release','frozen-p1536',
       '--device','cuda','--seed',str(seed),'--smoke','--smoke-steps','1000','--stop-after',str(steps),'--out',str(folder)]
  if resume_label:cmd+=['--resume',str(ROOT/'t4-state'/resume_label/str(seed)/'checkpoint.pt')]
  env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
  log=(folder/'console.txt').open('w')
  jobs.append((subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT),log,folder))
  print('Started',label,'seed',seed,'GPU',gpu,flush=True)
 for process,log,folder in jobs:
  result=process.wait();log.close()
  if result:raise RuntimeError('Run failed; inspect '+str(folder/'console.txt'))
 print('Completed',label)
pair('stopped',4)
pair('resumed',8,'stopped')
pair('uninterrupted',8)
'''))
# Resume identity includes the output-independent configuration, so both arms share the schedule.
cells.append(c('''from week2.growth_optimizer import tree_sha256
for seed in (1234,1235):
 def load(label):return torch.load(ROOT/'t4-state'/label/str(seed)/'checkpoint.pt',map_location='cpu',weights_only=False)
 a,b=load('resumed'),load('uninterrupted')
 checks={k:tree_sha256(a[k])==tree_sha256(b[k]) for k in ['model','optimizer','stream','torch_rng','cuda_rng','python_rng','trace','ntp_trace','step']}
 norm=lambda q:(q[0],q[1].tolist(),*q[2:])
 checks['numpy_rng']=tree_sha256(norm(a['numpy_rng']))==tree_sha256(norm(b['numpy_rng']))
 assert all(checks.values()),checks
 rows=[json.loads(line) for line in (ROOT/'t4-state/uninterrupted'/str(seed)/'metrics.jsonl').read_text().splitlines()]
 warm=[r for r in rows if r['step']>=3]
 rate=sum(r['train/scored_tokens'] for r in warm)/(sum(r['perf/step_ms'] for r in warm)/1000)
 print('Seed',seed,'resume PASS; useful tokens/sec:',round(rate,1),'100M training-only hours:',round(100000000/rate/3600,1))
 print('Peak allocated GiB:',max(r['t4_peak_gpu_gib'] for r in rows))
 print('Engineering results only. Full-budget FP32 quality training remains disabled.')
'''))
cells.append(m('This version performs sizing and exact ordinary resume checks only. Initial heldout evaluation is skipped for these engineering checks; no BPB result is claimed. It does not establish trained-source recovery or architecture quality, and does not launch a longer pilot. Save t4-state before ending the session. Actual T4 execution remains untested locally.'))
p=O/'g5-growth-kaggle-t4.ipynb';p.write_text(json.dumps(dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=5),indent=2),encoding='utf8')
print(p)
