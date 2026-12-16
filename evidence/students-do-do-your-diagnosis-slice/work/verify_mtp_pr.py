from pathlib import Path
import subprocess,sys,os,json,math,difflib,zipfile
root=Path('outputs/g5-mtp-objective-pr').resolve();team=root/'teams/05-architecture';base=Path('outputs/lab-review-2026-10-30/snapshot/teams/05-architecture').resolve()
env=os.environ.copy();env.update(PYTHONPATH=str(Path('outputs/team5-master-review/teams/05-architecture/harness/vendor').resolve()),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
results=[]
def cmd(name,args):
 r=subprocess.run([sys.executable,*map(str,args)],capture_output=True,text=True,env=env)
 results.append(dict(name=name,exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr));print(name,r.returncode,flush=True)
 if r.returncode: print(r.stderr)
cmd('base_config',[team/'harness/check_config.py',team/'configs/config_v0.yaml'])
cmd('tiny_config',[team/'harness/check_config.py',team/'configs/config_v0.yaml','--tiny',team/'configs/small/tiny_moe.yaml'])
cmd('unit_tests',['-m','unittest','discover','-s',team/'tests','-v'])
for label,path in [('baseline',base),('run_a',team),('run_b',team)]:
 cmd(label,[path/'harness/train.py','--config',path/'configs/config_v0.yaml','--tiny',path/'configs/small/tiny_moe.yaml','--out',root/'verification'/label])
v=root/'verification';a=v/'run_a/losses.txt';b=v/'run_b/losses.txt';old=v/'baseline/losses.txt'
rows=[json.loads(x) for x in (v/'run_a/metrics.jsonl').read_text().splitlines()]
proof=dict(steps=len(rows),repeat_trace_identical=a.read_bytes()==b.read_bytes(),legacy_trace_preserved=a.read_bytes()==old.read_bytes(),first_ntp=rows[0]['loss_ntp'],last_ntp=rows[-1]['loss_ntp'],nonfinite_loss_values=sum(not math.isfinite(row[k]) for row in rows for k in ['loss_ntp','loss_mtp','loss_total']),max_total_formula_roundoff=max(abs(r['loss_total']-(r['loss_ntp']+r['loss_mtp'])) for r in rows))
report=dict(snapshot='de2914755709abcd685fab28aab029ae0a07cfc7',commands=results,proof=proof,python=sys.executable,dependency_note='CPU torch 2.5.1; existing audited vendor supplied through PYTHONPATH because kronecker_embeddings is not installed. This does not establish fresh-environment installation or CUDA correctness.')
(root/'VERIFICATION.json').write_text(json.dumps(report,indent=2),encoding='utf8')
patch=[]
for name in (root/'CHANGED_FILES.txt').read_text().splitlines():
 rel=Path(name).relative_to('teams/05-architecture');original=base/rel;new=root/name
 patch.extend(difflib.unified_diff(original.read_text().splitlines(True) if original.exists() else [],new.read_text().splitlines(True),fromfile='a/'+name if original.exists() else '/dev/null',tofile='b/'+name))
(root/'changes.patch').write_text(''.join(patch),encoding='utf8')
with zipfile.ZipFile(root.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
 for f in root.rglob('*'):
  if f.is_file() and '__pycache__' not in f.parts:z.write(f,f.relative_to(root))
print(json.dumps(proof))
assert all(x['exit_code']==0 for x in results) and proof['repeat_trace_identical'] and proof['legacy_trace_preserved']
