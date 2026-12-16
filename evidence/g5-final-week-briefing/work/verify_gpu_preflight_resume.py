import json
import os
from pathlib import Path
import subprocess
import sys

from verify_eos_replay import compare

ROOT=Path(__file__).resolve().parents[1]
source=ROOT/'outputs/gpu-experts-preflight'
base=json.loads((source/'command.json').read_text(encoding='utf8'))
outputs={name:ROOT/'outputs'/('gpu-experts-'+name) for name in ['partial','resumed']}
commands=[]
for name in ['partial','resumed']:
    command=list(base)
    command[command.index('--out')+1]=str(outputs[name])
    if name=='partial':command+=['--stop-after','2']
    else:command[command.index('--resume')+1]=str(outputs['partial']/'checkpoint.pt')
    commands.append(command)
    with (ROOT/'outputs'/('gpu-experts-'+name+'.log')).open('w',encoding='utf8') as log:
        result=subprocess.run(command,cwd=ROOT/'work/growth-experiment-preflight',
            env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8'),
            stdout=log,stderr=subprocess.STDOUT,timeout=120)
    if result.returncode:raise RuntimeError(name)
    print(json.dumps({'completed':name}),flush=True)
checks=compare(source/'native',outputs['resumed'])
report=dict(status='PASS_ENGINEERING_ONLY',parameters=89696545,device='cuda',
    scope='Same-GPU bf16 ordinary stop after update 2, resume to update 4, compare with uninterrupted four-update grown model.',
    checks=checks,commands=commands,hard_kill_test=False,quality_result=False)
(ROOT/'outputs/gpu-resume-preflight.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
print(json.dumps({'status':report['status'],'checks':checks}),flush=True)
