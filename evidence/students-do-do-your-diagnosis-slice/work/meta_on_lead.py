from pathlib import Path
import sys,json,numpy as np,torch
team=Path('outputs/g5-week2-harness-on-lead/teams/05-architecture').resolve();sys.path.insert(0,str(team/'harness'))
from week2.config import load_runtime,load,merge
from week2.model import LanguageModel
with np.load('outputs/team5-pilot-tokenizer-v0-2026-11-01/artifacts/raw_table_v0_P32.npz',allow_pickle=False) as z:rows=z['bytes'];lengths=z['lengths']
report=[]
for profile in ['t1','t2','t3']:
 cfg=merge(load_runtime(team/f'configs/arms/{profile}.yaml'),load(team/'configs/week2/smoke_resolution.yaml'))
 with torch.device('meta'):m=LanguageModel(cfg['model'],rows,lengths)
 assert m.head is None
 report.append({'profile':profile.upper(),'actual_tied_ke_parameters':m.parameter_count(),'head_mode':cfg['model']['head_mode'],'source':'canonical lead arm + explicit provisional smoke choices','construction':'meta device only; no real T2/T3 runtime claimed','batch':cfg['run']['batch_size'],'context':cfg['model']['block_size'],'steps':cfg['run']['steps']})
(team/'results/harness_on_lead/profile_construction.json').write_text(json.dumps(report,indent=2),encoding='utf8');print(json.dumps(report))
