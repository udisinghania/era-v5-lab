import json,pathlib,sys
R=pathlib.Path('outputs/team5-architecture-sandbox-2026-10-25').resolve();sys.path.insert(0,str(R/'harness'))
import torch
from check_config import load_config
from model import Model
c=load_config(R/'configs/optional_100m_kaggle.json');model=Model(c,'D:/github_repos/BrahmicTokenizer-131K/tokenizer.json')
parts={}
for name,p in model.named_parameters():
 key='kronecker' if name.startswith('embedding.') else 'output_head' if name.startswith('head.') else 'body'
 parts[key]=parts.get(key,0)+p.numel()
report=dict(status='INSTANTIATED_CPU_ONLY_NO_FORWARD_NO_TRAINING',total_parameters=sum(p.numel() for p in model.parameters()),parts=parts,config='configs/optional_100m_kaggle.json',ddp_status='NOT_VERIFIED_FOR_THIS_NEW_ARCHITECTURE')
(R/'reports/optional_100m_inspection.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
