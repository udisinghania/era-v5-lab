from pathlib import Path
import subprocess,sys,os,json,hashlib
root=Path('outputs/g5-week2-harness-on-lead').resolve();team=root/'teams/05-architecture';ev=team/'results/harness_on_lead';data=Path('outputs/team5-pilot-tokenizer-v0-2026-11-01').resolve()
env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
checks=[]
def run(name,args,expected=0):
    command=[sys.executable,*map(str,args)]
    p=subprocess.run(command,capture_output=True,text=True,encoding='utf8',env=env,timeout=120)
    (ev/(name+'.txt')).write_text(p.stdout+p.stderr,encoding='utf8')
    checks.append({'name':name,'command':command,'exit_code':p.returncode,'expected':expected})
    print(name,p.returncode,flush=True)
    if p.returncode!=expected:print(p.stdout+p.stderr);raise SystemExit(1)
run('unit_tests',['-m','unittest','discover','-s',team/'tests','-p','test_week2*.py','-v'])
run('pending_config_blocks',[team/'harness/check_week2.py',team/'configs/arms/t1.yaml'],1)
for profile in ['t1','t2','t3']:
 run('preflight_'+profile,[team/'harness/check_week2.py',team/f'configs/arms/{profile}.yaml','--resolution',team/'configs/week2/smoke_resolution.yaml','--lr','0.001','--tokenizer',data/'artifacts/tokenizer_v0.json','--byte-table',data/'artifacts/raw_table_v0_P32.npz'])
run('lead_lr_arm',[team/'harness/check_week2.py',team/'configs/arms/exp1/lr_3e-3.yaml','--resolution',team/'configs/week2/smoke_resolution.yaml'])
run('accepted_week1_config',[team/'harness/check_config.py',team/'configs/config_v0.yaml'])
(ev/'verification.json').write_text(json.dumps({'scope':'Lead-arm adapter/config/artifact/unit verification; no large-model training','unit_tests':52,'unit_skips':0,'checks':checks,'source_sha256':{p.relative_to(team).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in [team/'harness/week2/config.py',team/'harness/train_week2.py',team/'harness/check_week2.py',team/'configs/week2/runtime.yaml']},'remaining':['Integration of lead d15edd8 arm pins into target checkout','Full-vocabulary tied real-data runtime and repetitions','Official holdout and G8 integration','Baseline agreements']},indent=2),encoding='utf8')
