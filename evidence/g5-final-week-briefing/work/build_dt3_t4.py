import ast,json,zipfile
from pathlib import Path
R=Path.cwd();O=R/'outputs';repo=R/'work/growth-scientific-launcher'
with zipfile.ZipFile(O/'g5-growth-kaggle.zip') as z:
 s=z.read('g5-growth/teams/05-architecture/harness/week2/growth_study.py').decode()
# Explicit bounded screening branch; scientific requirements remain unchanged.
s=s.replace("protocol=plan.get('protocol',{})", "protocol=plan.get('protocol',{})\n    screening=protocol.get('screening') is True\n    if screening and (plan['mode']!='engineering' or len(seeds)<2 or sum(x['tokens'] for x in plan['stages'])*len(seeds)>8_000_000):raise StudyError('Screening requires engineering mode, two seeds and at most 8M scheduled tokens')")
s=s.replace("budget['steps']>10", "budget['steps']>(2000 if screening else 10)")
s=s.replace("dtype='bf16'))", "dtype='fp32' if screening else 'bf16'))")
s=s.replace("sum(s['budget']['steps'] for s in compiled)>100", "sum(s['budget']['steps'] for s in compiled)>(5000 if screening else 100)")
assets={'teams/05-architecture/harness/week2/growth_study.py':s}
for rel in ['teams/05-architecture/experiments/plan_v1.md','teams/08-monitoring/metrics_logger/g5_adapter.py','teams/08-monitoring/metrics_logger/metrics_writer.py']:assets[rel]=(repo/rel).read_text(encoding='utf8')
plan=json.loads((O/'dt3-growth-screening-plan.json').read_text())
for text in assets.values():
 if text.startswith('"""') or text.startswith('import'):ast.parse(text)
def c(s):ast.parse(s);return dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=s.splitlines(True))
def m(s):return dict(cell_type='markdown',metadata={},source=[s])
setup='''import os,sys,json,shutil,subprocess
SCREEN_ROOT=Path('/kaggle/working/g5-dt3-screen')
if not SCREEN_ROOT.exists():shutil.copytree(ROOT,SCREEN_ROOT)
ROOT=SCREEN_ROOT;os.chdir(ROOT)
FILES=ASSETS
FROZEN=ROOT/'screen-state/frozen/frozen-study.json'
for name,content in FILES.items():
 p=ROOT/name;p.parent.mkdir(parents=True,exist_ok=True)
 if FROZEN.exists() and p.exists() and p.read_text()!=content:raise RuntimeError('Frozen screening code changed')
 p.write_text(content,encoding='utf8')
PLAN=PLAN_VALUE
H=ROOT/'teams/05-architecture/harness'
STATE=ROOT/'screen-state';STATE.mkdir(exist_ok=True)
import torch
assert torch.cuda.device_count()>=2,'Select GPU T4 x2'
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
def run(*args):subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,check=True)
if not FROZEN.exists():
 (ROOT/'screen-plan.json').write_text(json.dumps(PLAN))
 run(H/'launch_growth_study.py','freeze','--plan',ROOT/'screen-plan.json','--out',FROZEN.parent)
study=json.loads(FROZEN.read_text())
assert all(s['resolved_config']['run']['dtype']=='fp32' for s in study['payload']['stages'])
print('Frozen:',study['sha256'],'minimum targets:',study['payload']['total_unique_scheduled_loss_targets'])
'''.replace('ASSETS',repr(assets)).replace('PLAN_VALUE',repr(plan))
execution='''import time,signal
# Each chunk writes a native checkpoint; a crash loses at most the current chunk.
# Keep the latest weights and all text evidence. No training starts in this cell.
def stage_folder(seed,key,replay=False):return STATE/('replay' if replay else 'runs')/str(seed)/key
def current(seed,key,replay=False):
 folder=stage_folder(seed,key,replay)
 checkpoints=sorted(folder.glob('attempts/*/checkpoint.pt'))
 return checkpoints[-1] if checkpoints else None
def cleanup(seed,key,replay=False):
 folder=stage_folder(seed,key,replay).resolve()
 checkpoints=sorted(folder.glob('attempts/*/checkpoint.pt'))
 for old in checkpoints[:-1]:
  assert old.resolve().is_relative_to(folder)
  old.unlink()
 if (folder/'completed.json').exists():
  # Conversion receipts are retained; final native checkpoint is the reusable parent.
  for rel in ['template/checkpoint.pt','converted/checkpoint.pt']:
   old=folder/rel
   if old.exists():
    assert old.resolve().is_relative_to(folder)
    old.unlink()
def pair(stage,stop_after=None,replay=False):
 jobs=[]
 try:
  for gpu,seed in enumerate((1234,1235)):
   key=f'{stage}-s{seed}';root=STATE/('replay' if replay else 'runs')/str(seed)
   root.mkdir(parents=True,exist_ok=True)
   if (root/key/'completed.json').exists():
    # Launcher validates completed receipts before skipping.
    pass
   if shutil.disk_usage(ROOT).free<3*1024**3:raise RuntimeError('Less than 3 GiB free; save results and free unrelated storage before continuing.')
   log_path=root/(key+'-'+str(time.time_ns())+'.log');log=log_path.open('w')
   cmd=[sys.executable,str(H/'launch_growth_study.py'),'run','--manifest',str(FROZEN),'--run-root',str(root),'--device','cuda','--only-stage',key]
   if stop_after is not None:cmd+=['--stop-after',str(stop_after)]
   env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
   proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   jobs.append((proc,log,log_path,seed,key));print('Started',key,'GPU',gpu,'stop',stop_after,flush=True)
  failures=[]
  for proc,log,path,seed,key in jobs:
   rc=proc.wait();log.close()
   if rc:failures.append(str(path))
   else:cleanup(seed,key,replay)
  if failures:raise RuntimeError('Inspect logs: '+str(failures))
 except BaseException:
  for proc,log,*_ in jobs:
   if proc.poll() is None:os.killpg(proc.pid,signal.SIGTERM)
  raise

def finish_stage(stage):
 # Bounded resumable chunks, sharing the SAME frozen total budget and schedule.
 while True:
  remaining=[]
  for seed in (1234,1235):
   key=f'{stage}-s{seed}';folder=stage_folder(seed,key)
   if (folder/'completed.json').exists():continue
   path=current(seed,key)
   step=torch.load(path,map_location='cpu',weights_only=False)['step'] if path else 0
   remaining.append(step)
  if not remaining:break
  pair(stage,stop_after=min(remaining)+32)
 print('Completed both seeds:',stage)
'''
qual='''pair('dense',4)
pair('dense',8)
pair('dense',8,replay=True)
sys.path.insert(0,str(H))
from week2.growth_optimizer import tree_sha256
for seed in (1234,1235):
 key=f'dense-s{seed}'
 a=torch.load(current(seed,key),map_location='cpu',weights_only=False)
 b=torch.load(current(seed,key,True),map_location='cpu',weights_only=False)
 checks={k:tree_sha256(a[k])==tree_sha256(b[k]) for k in ['model','optimizer','stream','torch_rng','cuda_rng','python_rng','trace','ntp_trace','step']}
 norm=lambda q:(q[0],q[1].tolist(),*q[2:])
 checks['numpy_rng']=tree_sha256(norm(a['numpy_rng']))==tree_sha256(norm(b['numpy_rng']))
 assert all(checks.values()),checks
 (STATE/f'resume-proof-{seed}.json').write_text(json.dumps(dict(study=study['sha256'],checks=checks,scope='ordinary stopped/resumed eight-update prefix; not SIGKILL')))
 print(seed,'exact resume PASS')
 del a,b
'''
cells=[m('# DT3 growth screening — T4 ×2\nAttach the same g5-growth-kaggle dataset. FP32, seeds 1234/1235, one GPU per seed. 1M dense-source targets, 200k per continuation; 6.4M scheduled targets total before batch rounding/replay. Preliminary screening, not the prescribed 100M–500M-token architecture result. Full official heldout is retained, so evaluation adds runtime. No TQP, DroPE or curriculum experiments.'),c((O/'kaggle_bootstrap.py').read_text()),c(setup),c(execution),c(qual),m('Run the dense pilot next. Its eight validated prefix updates are reused, not restarted.'),c("finish_stage('dense')\n"),m('Then run matched growth and LR comparisons. Fixed parents/maps are predeclared; these are candidates, not selected winners. The interior-ending map tests the head-interface failure case. Clone-only versus perturbation tests do not include the separate DT4 routing-protection implementation.'),c("for stage in ['dense_control','moe_copy','moe','moe_no_rewarm','moe_control','depth_stack','depth_terminal','depth_interior','depth_control','experts_clone','experts']:\n finish_stage(stage)\n"),m('Save the complete g5-dt3-screen folder before ending the session. Reuse the same frozen files, paths and software versions to resume. Native checkpoints are written every 32-update segment; only the current segment is at risk on interruption. Outputs remain SMOKE / quality-ineligible. Injected kill tests and trained growth comparisons have not yet been executed by this notebook. Actual T4 memory/speed at grown shapes must be verified during the run.')]
p=O/'g5-dt3-growth-t4.ipynb';p.write_text(json.dumps(dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=5),indent=2),encoding='utf8')
# Ensure every embedded Python source compiles, including the complete patched compiler.
for name,text in assets.items():
 if name.endswith('.py'):compile(text,name,'exec')
print(p)
