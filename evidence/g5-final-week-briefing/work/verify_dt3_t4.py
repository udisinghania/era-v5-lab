import ast,json,shutil,subprocess,sys,os
from pathlib import Path
R=Path.cwd();n=json.loads((R/'outputs/g5-dt3-growth-t4.ipynb').read_text());tree=ast.parse(''.join(n['cells'][2]['source']))
values={node.targets[0].id:ast.literal_eval(node.value) for node in tree.body if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id in ('FILES','PLAN')}
d=R/'work/dt3-t4-validation'
if not d.exists():shutil.copytree(R/'work/kaggle-ready/g5-growth',d)
for name,content in values['FILES'].items():
 p=d/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(content,encoding='utf8')
(d/'screen-plan.json').write_text(json.dumps(values['PLAN']))
env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
with (R/'outputs/dt3-t4-freeze-check.txt').open('w') as f:
 result=subprocess.run([sys.executable,str(d/'teams/05-architecture/harness/launch_growth_study.py'),'freeze','--plan',str(d/'screen-plan.json'),'--out',str(d/'frozen')],cwd=d,env=env,stdout=f,stderr=subprocess.STDOUT)
print(result.returncode)
print((R/'outputs/dt3-t4-freeze-check.txt').read_text()[-1500:])
