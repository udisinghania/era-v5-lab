"""Bounded native-controller checks; never complete a scientific training budget."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT/'work/growth-scientific-launcher'
LAUNCH = REPO/'teams/05-architecture/harness/launch_growth_study.py'
OUT = ROOT/'outputs'
env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')

def call(args, log):
    with (OUT/log).open('w', encoding='utf8') as stream:
        result = subprocess.run([sys.executable, str(LAUNCH), *map(str,args)], cwd=REPO,
                                env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=300)
    print(log, result.returncode, flush=True)
    if result.returncode:
        raise SystemExit((OUT/log).read_text(encoding='utf8')[-3000:])

if sys.argv[1] == 'controller':
    plan = json.loads((OUT/'growth-study-engineering-plan.json').read_text(encoding='utf8'))
    plan['study_id'] = 'g5-controller-final'
    path = OUT/'controller-final-plan.json'
    path.write_text(json.dumps(plan,indent=2),encoding='utf8')
    frozen = OUT/'frozen-controller-final'
    call(['freeze','--plan',path,'--out',frozen], 'controller-final-freeze.txt')
    manifest = frozen/'frozen-study.json'
    root = ROOT/'work/controller-final-run'
    call(['run','--manifest',manifest,'--run-root',root,'--only-stage','dense-s1234','--stop-after',1], 'controller-final-stop.txt')
    call(['run','--manifest',manifest,'--run-root',root,'--only-stage','dense-s1234'], 'controller-final-resume.txt')
    call(['run','--manifest',manifest,'--run-root',root,'--only-stage','dense-s1234'], 'controller-final-skip.txt')
    call(['run','--manifest',manifest,'--run-root',ROOT/'work/controller-final-control','--only-stage','dense-s1234'], 'controller-final-fresh.txt')
    call(['run','--manifest',manifest,'--run-root',root,'--only-stage','moe-s1234','depth-s1234','experts-s1234'], 'controller-final-growth.txt')
else:
    plan = json.loads((OUT/'dense-source-validation-plan.json').read_text(encoding='utf8'))
    plan['study_id'] = 'g5-source-ready-final'
    checksums = Path(plan['inputs']['heldout_checksums'])
    checksum = OUT/'heldout_v1.sha256'
    matching = [line for line in checksums.read_text(encoding='utf8').splitlines()
                if line.split()[-1] == 'heldout_v1.jsonl']
    assert len(matching) == 1
    checksum.write_text(matching[0]+'\n', encoding='utf8')
    plan['inputs']['heldout_source_checksums'] = str(checksums)
    plan['inputs']['heldout_checksums'] = str(checksum)
    path = OUT/'source-ready-proof-plan.json'
    path.write_text(json.dumps(plan,indent=2),encoding='utf8')
    frozen = OUT/'frozen-source-ready-final'
    call(['freeze','--plan',path,'--out',frozen], 'source-ready-freeze.txt')
    common = ['run','--manifest',frozen/'frozen-study.json','--run-root',ROOT/'work/source-ready-final',
              '--device','cuda','--only-stage','dense-s1235']
    call([*common,'--stop-after',2], 'source-ready-stop.txt')
    call([*common,'--stop-after',4], 'source-ready-resume.txt')
