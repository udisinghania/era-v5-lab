"""Exercise embedded notebook assets in an isolated copy of the uploaded ZIP contents."""
import ast
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
notebook=json.loads((ROOT/'outputs/g5-growth-kaggle-tpu.ipynb').read_text(encoding='utf8'))
tree=ast.parse(''.join(notebook['cells'][3]['source']))
files=next(ast.literal_eval(node.value) for node in tree.body if isinstance(node,ast.Assign)
           and any(isinstance(t,ast.Name) and t.id=='FILES' for t in node.targets))
dest=ROOT/'work/tpu-portable-validation'
if not dest.exists():shutil.copytree(ROOT/'work/kaggle-ready/g5-growth',dest)
for name,content in files.items():
    path=dest/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(content,encoding='utf8')
env=dict(os.environ,G5_HARNESS=str(dest/'teams/05-architecture/harness'),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
def run(args,log):
    with (ROOT/'outputs'/log).open('w',encoding='utf8') as f:
        result=subprocess.run([sys.executable,*map(str,args)],cwd=dest,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=120)
    if result.returncode:raise RuntimeError((ROOT/'outputs'/log).read_text(encoding='utf8'))
    print(log,'PASS',flush=True)
run(['-m','unittest','test_tpu_port','-v'],'tpu-portable-tests.txt')
run([dest/'teams/05-architecture/harness/check_growth_checkpoint_readiness.py','--out',
     ROOT/'outputs/tpu-portable-native-checkpoint.json'],'tpu-portable-native-checkpoint-run.txt')
plan=json.loads((dest/'study-plan.json').read_text(encoding='utf8'))
plan.update(mode='engineering',study_id='g5-tpu-package-config-check-v2',batch_size=8,micro_batch_size=1)
plan['protocol']['device']='cpu'
for stage in plan['stages']:
    stage['tokens']=1
    if stage['id'] in {'depth_terminal','depth_interior','depth_control','experts'}:
        stage['model']['n_layer']=9;stage['model']['attn_pattern']=['G']*9
    if stage['id']=='depth_terminal':stage['conversion']['layer_map']=[0,1,2,3,3,4,5,6,7]
    elif stage['id']=='depth_interior':stage['conversion']['layer_map']=[0,1,2,3,4,5,6,7,3]
(dest/'package-check-plan.json').write_text(json.dumps(plan),encoding='utf8')
if not (dest/'package-check-frozen-v2/frozen-study.json').exists():
    run([dest/'teams/05-architecture/harness/launch_growth_study.py','freeze','--plan',dest/'package-check-plan.json',
         '--out',dest/'package-check-frozen-v2'],'tpu-package-config-check.txt')
frozen=json.loads((dest/'package-check-frozen-v2/frozen-study.json').read_text(encoding='utf8'))
assert len(frozen['payload']['stages'])==16
assert all(49_000_000<=stage['parameter_count']<=100_000_000 for stage in frozen['payload']['stages'])
print('16 stage/seed configurations resolve using only packaged files.',flush=True)
print('Every prototype is within 49M–100M parameters.',flush=True)
