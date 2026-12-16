from pathlib import Path
import subprocess,sys,os,json
root=Path('outputs/g5-week2-harness').resolve();team=root/'teams/05-architecture';art=root/'local_artifacts';e=team/'results/harness_week2';e.mkdir(parents=True,exist_ok=True)
env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
commands=[]
def run(name,args,expected=0):
 cmd=[sys.executable,*map(str,args)]
 p=subprocess.run(cmd,capture_output=True,text=True,encoding='utf8',env=env,timeout=240)
 (e/(name+'.txt')).write_text(p.stdout+p.stderr,encoding='utf8')
 commands.append({'name':name,'command':cmd,'exit_code':p.returncode,'expected_exit_code':expected})
 (e/'commands.json').write_text(json.dumps(commands,indent=2),encoding='utf8')
 print(name,p.returncode,flush=True)
 if p.returncode!=expected: print(p.stdout+p.stderr);raise SystemExit(1)
 return p
run('unit_tests',['-m','unittest','discover','-s',team/'tests','-p','test_week2*.py','-v'])
run('pending_config_blocks',[team/'harness/check_week2.py',team/'configs/week2/t1.yaml'],1)
for n in ['t1','t2','t3']:
 run('preflight_'+n,[team/'harness/check_week2.py',team/f'configs/week2/{n}.yaml','--resolution',team/'configs/week2/smoke_resolution.yaml','--lr','0.001','--tokenizer',art/'tokenizer_v0.json','--byte-table',art/'raw_table_v0_P32.npz'])
base=[team/'harness/train_week2.py','--config',team/'configs/week2/t1.yaml','--arm',team/'configs/arms/exp1/lr_1e-3.yaml','--tokenizer',art/'tokenizer_v0.json','--byte-table',art/'raw_table_v0_P32.npz','--train-data',art/'train_fixture.jsonl','--heldout-data',art/'heldout_fixture.jsonl','--seed','1234','--smoke','--smoke-steps','3','--smoke-seq-len','8','--smoke-batch-size','1']
for name in ['cpu_a','cpu_b']:
 run(name,[*base,'--device','cpu','--no-checkpoint','--out',root/'local_runs'/name])
a=root/'local_runs/cpu_a';b=root/'local_runs/cpu_b'
proof={'cpu_trace_identical':(a/'losses.txt').read_bytes()==(b/'losses.txt').read_bytes(),'cpu_total_trace_identical':(a/'total_losses.txt').read_bytes()==(b/'total_losses.txt').read_bytes(),'cpu_models_identical':json.loads((a/'summary.json').read_text())['final_model_sha256']==json.loads((b/'summary.json').read_text())['final_model_sha256']}
# Same 3-step schedule, interrupted after step 1, then resumed into a fresh output.
run('cpu_pause',[*base,'--device','cpu','--stop-after','1','--out',root/'local_runs/cpu_pause'])
run('cpu_resume',[*base,'--device','cpu','--no-checkpoint','--resume',root/'local_runs/cpu_pause/checkpoint.pt','--out',root/'local_runs/cpu_resume'])
r=root/'local_runs/cpu_resume'
proof.update(cpu_resume_trace_identical=(a/'losses.txt').read_bytes()==(r/'losses.txt').read_bytes(),cpu_resume_model_identical=json.loads((a/'summary.json').read_text())['final_model_sha256']==json.loads((r/'summary.json').read_text())['final_model_sha256'])
for name in ['cuda_a','cuda_b']:
 run(name,[*base,'--device','cuda','--no-checkpoint','--out',root/'local_runs'/name])
g1=root/'local_runs/cuda_a';g2=root/'local_runs/cuda_b'
proof.update(cuda_trace_identical=(g1/'losses.txt').read_bytes()==(g2/'losses.txt').read_bytes(),cuda_total_trace_identical=(g1/'total_losses.txt').read_bytes()==(g2/'total_losses.txt').read_bytes(),cuda_models_identical=json.loads((g1/'summary.json').read_text())['final_model_sha256']==json.loads((g2/'summary.json').read_text())['final_model_sha256'])
(e/'determinism.json').write_text(json.dumps(proof,indent=2),encoding='utf8')
print(json.dumps(proof),flush=True)
assert all(proof.values())
# Copy text evidence only. Raw corpora, tokenizer/table and checkpoints stay local.
for name in ['cpu_a','cpu_b','cpu_resume','cuda_a','cuda_b']:
 for f in ['manifest.json','summary.json','losses.txt','total_losses.txt','metrics.jsonl']:
  dest=e/name/f;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((root/'local_runs'/name/f).read_bytes())
