from pathlib import Path
import subprocess,sys,json,os,hashlib,importlib.util,copy
root=Path('outputs/lab-review-2026-10-30').resolve();g5=root/'snapshot/teams/05-architecture';e=root/'checks';e.mkdir(exist_ok=True)
commands=[]
def run(name,args,extra=None):
 env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
 if extra:env.update(extra)
 p=subprocess.run([sys.executable,*map(str,args)],capture_output=True,text=True,encoding='utf8',env=env,timeout=120)
 (e/(name+'.txt')).write_text(p.stdout+p.stderr,encoding='utf8');commands.append({'name':name,'exit_code':p.returncode,'stdout':p.stdout,'stderr':p.stderr});print(name,p.returncode,flush=True);return p
run('g5_base_checker',[g5/'harness/check_config.py',g5/'configs/config_v0.yaml'])
run('g5_tiny_checker',[g5/'harness/check_config.py',g5/'configs/config_v0.yaml','--tiny',g5/'configs/small/tiny_moe.yaml'])
run('g5_train_clean_environment',[g5/'harness/train.py','--config',g5/'configs/config_v0.yaml','--tiny',g5/'configs/small/tiny_moe.yaml','--out',e/'clean_run'])
vendor=Path('outputs/team5-master-review/teams/05-architecture/harness/vendor').resolve()
for name in ['a','b']:
 run('g5_controlled_cpu_'+name,[g5/'harness/train.py','--config',g5/'configs/config_v0.yaml','--tiny',g5/'configs/small/tiny_moe.yaml','--out',e/('cpu_'+name)],{'PYTHONPATH':str(vendor)})
import yaml
spec=importlib.util.spec_from_file_location('lab_g5_check',g5/'harness/check_config.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
base=mod.load_settings(g5/'configs/config_v0.yaml');tiny=g5/'configs/small/tiny_moe.yaml';probes={}
cases={
'duplicate_seed':base+[{'key':'run.seed','value':7,'source':'audit duplicate'}],
'zero_head_count':[dict(x,value=0,open=False) if x['key']=='model.n_head' else x for x in base],
'wrong_gradient_clip_type':[dict(x,value='banana') if x['key']=='run.grad_clip' else x for x in base],
'unimplemented_optimizer':[dict(x,value='unsupported_optimizer') if x['key']=='optim.name' else x for x in base],
}
for name,items in cases.items():probes[name]={'errors_after_merge':mod.errors_for(mod.merge(items,None))}
over=e/'unknown_override.yaml';over.write_text('overrides:\n  - key: made.up.parameter\n    value: 42\n    source: audit unknown field\n');probes['unknown_override']={'errors_after_merge':mod.errors_for(mod.merge(base,over))}
a=(e/'cpu_a/losses.txt');b=(e/'cpu_b/losses.txt');proof={}
if a.exists() and b.exists():
 values=[float(x) for x in a.read_text().splitlines()];records=[json.loads(x) for x in (e/'cpu_a/metrics.jsonl').read_text().splitlines()];committed=(g5/'experiments/evidence/run_a/losses.txt')
 proof={'stored_loss_files_identical':a.read_bytes()==b.read_bytes(),'steps':len(values),'first_loss':values[0],'last_loss':values[-1],'strictly_decreasing':all(y<x for x,y in zip(values,values[1:])),'nonfinite_metrics':sum(not __import__('math').isfinite(v) for row in records for v in row.values() if isinstance(v,float)),'metrics_keys':list(records[0]),'committed_loss_files_identical':committed.read_bytes()==(g5/'experiments/evidence/run_b/losses.txt').read_bytes(),'dependency_note':'Fresh environment lacked kronecker_embeddings; controlled runs injected the existing audited bundle vendor through PYTHONPATH. No package installation or official source edits.'}
(e/'results.json').write_text(json.dumps({'commands':commands,'adversarial_probes':probes,'controlled_cpu_proof':proof},indent=2),encoding='utf8');print(json.dumps({'probes':probes,'proof':proof},indent=2),flush=True)
