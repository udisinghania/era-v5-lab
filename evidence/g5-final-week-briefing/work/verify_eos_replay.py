import json
from pathlib import Path
import sys
import torch

ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT/'work/growth-experiment-preflight'
sys.path.insert(0,str(REPO/'teams/05-architecture/harness'))
from week2.growth_optimizer import tree_sha256

def compare(full,resumed):
    a=torch.load(full/'checkpoint.pt',map_location='cpu',weights_only=False)
    b=torch.load(resumed/'checkpoint.pt',map_location='cpu',weights_only=False)
    keys=['model','optimizer','stream','torch_rng','cuda_rng','python_rng','trace','ntp_trace','step']
    checks={key:tree_sha256(a[key])==tree_sha256(b[key]) for key in keys}
    checks['growth_native']=json.dumps(a['growth_native'],sort_keys=True)==json.dumps(b['growth_native'],sort_keys=True)
    normalize=lambda x:(x[0],x[1].tolist(),*x[2:])
    checks['numpy_rng']=tree_sha256(normalize(a['numpy_rng']))==tree_sha256(normalize(b['numpy_rng']))
    checks['identity']=a['identity_sha256']==b['identity_sha256']
    fields=['step','loss_ntp','lr','muon_lr','train/scored_tokens','train/content_tokens','train/eos_targets']
    def trace(path):
        rows=[json.loads(line) for line in (path/'metrics.jsonl').read_text(encoding='utf8').splitlines()]
        return [{k:r.get(k) for k in fields} for r in rows if r['step']>0]
    checks['loss_lr_token_trace']=trace(full)==trace(resumed)
    if not all(checks.values()):raise ValueError(checks)
    return checks

if __name__=='__main__':
    run=ROOT/'work/native-pipeline-78f6aa83'
    stages={}
    for name in ['dense','dense_control','sparse','depth_stack','depth_interposed','depth_interior','experts','combined']:
        full=run/name/('full-completed' if name=='combined' else 'full')
        resumed=run/name/('resumed-completed' if name=='combined' else 'resumed')
        checks=compare(full,resumed) if name!='dense' else {}
        m=json.loads((full/'manifest.json').read_text(encoding='utf8'))
        stages[name]=dict(status='PASS',parameters=m['parameters'],full=str(full),
            replay_checks=checks,quality_result=False)
    out=dict(status='PASS_ENGINEERING_ONLY',stages=stages,
        scope='Eight native EOS-bearing shard-fixture paths; seven exact ordinary stop/resume comparisons',
        supervision_note='The 300-second wrapper ended after seven paths; the final prepared case was completed separately without rerunning the seven successful paths.',
        commands_file='native-eos-completion-commands.json',quality_result=False)
    (ROOT/'outputs/native-eos-pipeline-evidence.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'status':out['status'],'stages':len(stages),'exact_resumes':7}))
