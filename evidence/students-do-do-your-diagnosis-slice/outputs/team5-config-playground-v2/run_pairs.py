"""Explicitly opt-in orchestrator for six independent tiny runs in the sandbox."""
import argparse,json,os,pathlib,subprocess,sys,time
R=pathlib.Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--data-dir',required=True);p.add_argument('--tokenizer',required=True);a=p.parse_args()
if not a.run:print('NOT STARTED: pass --run after reading PLAN.md');sys.exit(0)
env=os.environ.copy();env['CUBLAS_WORKSPACE_CONFIG']=':4096:8';env['PYTHONHASHSEED']='1234'
for arm,cfg in [('normal_mixed','config.json'),('normal_adamw','normal_adamw.json'),('latent_mixed','latent_muon_adamw.json')]:
 for repeat in ['a','b']:
  output=R/'runs'/f'{arm}_{repeat}';log=R/'reports'/f'{arm}_{repeat}_console.txt'
  if output.exists():raise ValueError('Refuse to overwrite run: '+str(output))
  command=[sys.executable,str(R/'harness/train.py'),'--train','--device','cuda','--config',str(R/'configs'/cfg),'--data-dir',a.data_dir,'--tokenizer',a.tokenizer,'--out',str(output)]
  print('START',arm,repeat,flush=True);start=time.perf_counter()
  with log.open('w') as f:result=subprocess.run(command,env=env,stdout=f,stderr=subprocess.STDOUT)
  if result.returncode:print(log.read_text(),flush=True);raise SystemExit(result.returncode)
  print('COMPLETE',arm,repeat,'wall_seconds',round(time.perf_counter()-start,2),flush=True)
 pair=subprocess.run([sys.executable,str(R/'harness/compare_runs.py'),str(R/'runs'/f'{arm}_a'),str(R/'runs'/f'{arm}_b')],capture_output=True,text=True)
 (R/'reports'/f'{arm}_comparison.json').write_text(pair.stdout if pair.returncode==0 else pair.stdout+'\n'+pair.stderr)
 if pair.returncode:print(pair.stderr);raise SystemExit(pair.returncode)
 states=[json.loads((R/'runs'/f'{arm}_{r}'/'COMPLETED.json').read_text())['state_sha256'] for r in ['a','b']]
 if states[0]!=states[1]:raise ValueError('Final tensor states differ: '+arm)
 print('PAIR PASS',arm,'loss traces and final state identical',flush=True)
print('ALL SIX RUNS COMPLETE',flush=True)
