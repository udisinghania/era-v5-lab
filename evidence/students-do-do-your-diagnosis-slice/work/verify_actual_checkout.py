from pathlib import Path
import subprocess,sys,os,json,hashlib
team=Path('D:/github_repos/era-v5-lab/teams/05-architecture')
ev=Path('outputs/g5-checkout-review-2026-11-02').resolve();ev.mkdir(exist_ok=True)
env=os.environ.copy();env['PYTHONPATH']=str(Path('work/pytest_runtime').resolve());env['OMP_NUM_THREADS']='1';env['MKL_NUM_THREADS']='1'
checks=[]
def run(name,args,cwd=None):
 p=subprocess.run([sys.executable,*map(str,args)],env=env,cwd=cwd,capture_output=True,text=True,timeout=240)
 (ev/(name+'.txt')).write_text(p.stdout+p.stderr,encoding='utf8');print(name,p.returncode,flush=True)
 if p.returncode:print(p.stdout+p.stderr);raise SystemExit(1)
 checks.append(name)
run('pytest',['-m','pytest',team/'tests','-q','--cache-clear'])
run('unittest',['-m','unittest','discover','-s',team/'tests','-p','test_week2*.py','-q'])
assets=Path('outputs/team5-pilot-tokenizer-v0-2026-11-01/artifacts').resolve()
run('artifact_preflight',[team/'harness/check_week2.py',team/'configs/arms/exp1/lr_3e-3.yaml','--resolution',team/'configs/small/smoke_resolution.yaml','--tokenizer',assets/'tokenizer_v0.json','--byte-table',assets/'raw_table_v0_P32.npz'])
for name,docs in [('train',[{'id':'t1','text':'A small training sample.'}]),('heldout',[{'id':'v1','text':'An unseen evaluation.'}])]:
 (ev/(name+'.jsonl')).write_text(''.join(json.dumps(d)+'\n' for d in docs),encoding='utf8')
base=[team/'harness/train_week2.py','--config',team/'configs/arms/exp1/lr_3e-3.yaml','--tokenizer',assets/'tokenizer_v0.json','--byte-table',assets/'raw_table_v0_P32.npz','--train-data',ev/'train.jsonl','--heldout-data',ev/'heldout.jsonl','--device','cpu','--seed','1234','--smoke','--smoke-steps','2','--smoke-seq-len','8','--smoke-batch-size','1','--no-checkpoint']
for name in ['run_a','run_b']:run(name,[*base,'--out',ev/name])
assert (ev/'run_a/losses.txt').read_bytes()==(ev/'run_b/losses.txt').read_bytes()
assert json.loads((ev/'run_a/summary.json').read_text())['final_model_sha256']==json.loads((ev/'run_b/summary.json').read_text())['final_model_sha256']
base_saved=[x for x in base if x!='--no-checkpoint']
run('checkpoint_segment',[*base_saved,'--stop-after','1','--out',ev/'segment'])
run('resumed',[*base,'--resume',ev/'segment/checkpoint.pt','--out',ev/'resumed'])
assert (ev/'run_a/losses.txt').read_bytes()==(ev/'resumed/losses.txt').read_bytes()
assert json.loads((ev/'run_a/summary.json').read_text())['final_model_sha256']==json.loads((ev/'resumed/summary.json').read_text())['final_model_sha256']
required={'step' ,'tokens_per_second','loss_ntp','loss_mtp','loss','lr','gpu_alloc_gb','gradient_norm'}
for line in (ev/'run_a/metrics.jsonl').read_text().splitlines():assert required<=json.loads(line).keys()
summary={'checks':checks,'repeated_loss_trace':'byte-identical','scope':'CPU T1 dimensions with full vocabulary; two steps, reduced sequence 8 and batch 1; not experiment result','canonical_metrics_present':True,'resume_trace_and_final_weights':'identical'}
(ev/'verification.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary))
