from pathlib import Path
import sys,json,numpy as np,torch
team=Path('outputs/g5-week2-harness/teams/05-architecture').resolve();sys.path.insert(0,str(team/'harness'))
from week2.config import load,merge
from week2.model import LanguageModel
result=[]
rows=np.zeros((131072,32),dtype=np.uint8);lengths=np.ones(131072,dtype=np.int16)
for size in ['t1','t2','t3']:
 c=merge(load(team/f'configs/week2/{size}.yaml'),load(team/'configs/week2/smoke_resolution.yaml'))
 with torch.device('meta'):model=LanguageModel(c['model'],rows,lengths)
 untied=model.parameter_count();projection=model.embedding.projection.weight.numel();head=model.head.weight.numel()
 result.append({'size':size.upper(),'kronecker_untied_dense_parameters':untied,'projected_ke_tied_parameters':untied-head,'ordinary_table_tied_analytical_count':untied-projection,'note':'Meta construction and analytical alternative counts; no T2/T3 runtime or head approval claimed'})
p=team/'results/harness_week2/parameter_counts.json';p.write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result,indent=2))
