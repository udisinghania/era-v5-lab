from pathlib import Path
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import sys,json,math,torch
root=Path('outputs/g5-week2-harness').resolve();t=root/'teams/05-architecture';data=Path('outputs/team5-pilot-tokenizer-v0-2026-11-01').resolve();sys.path.insert(0,str(t/'harness'))
from week2.config import load,merge
from week2.artifacts import Artifacts
from week2.data import DocumentWindows
from week2.model import LanguageModel
from week2.evaluation import token_nll
c=merge(load(t/'configs/week2/t1.yaml'),load(t/'configs/week2/tied_ke_resolution.yaml'));a=Artifacts(data/'artifacts/tokenizer_v0.json',data/'artifacts/raw_table_v0_P32.npz')
# Direct config merge here is diagnostic only; no baseline or approval is changed.
torch.manual_seed(1234);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
m=LanguageModel(c['model'],a.bytes,a.lengths).cuda().eval();d=DocumentWindows(root/'local_artifacts/step3_real_data/train.jsonl',a,64)
x,y,b=d.batch([0],torch.device('cuda'));valid=y!=-100
with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):z=m(x,valid)
with torch.no_grad():
 z=z.float();v=z[valid];inputs=x[valid];targets=y[valid]
 stats={'scope':'Untrained initialization diagnostic, same weights/data, no updates and no approved scale selection',
 'd_model':256,'valid_tokens':int(valid.sum()),'logit_std':float(v.std()),'mean_max_logit':float(v.max(-1).values.mean()),
 'mean_input_token_logit':float(v.gather(1,inputs[:,None]).mean()),'mean_target_token_logit':float(v.gather(1,targets[:,None]).mean()),
 'top1_equals_input_fraction':float((v.argmax(-1)==inputs).float().mean()),
 'mean_ce_by_diagnostic_logit_multiplier':{str(s):float(token_nll(z*s,y)[valid].mean()) for s in [1.0,1/math.sqrt(256),1/256]},
 'implementation_unchanged':True,'status':'Scale needs an explicit design decision; finite execution alone does not establish useful initialization'}
(t/'results/harness_week2/step3_real_data/tied_initialization_diagnostic.json').write_text(json.dumps(stats,indent=2),encoding='utf8');print(json.dumps(stats,indent=2))
