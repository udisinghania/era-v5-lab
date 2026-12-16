"""Source/value audit for the open benchmark handoff contract; not executable config."""
import json,pathlib,sys
from check_config import pairs_unique
p=pathlib.Path(sys.argv[1]) if len(sys.argv)>1 else pathlib.Path(__file__).resolve().parents[1]/'benchmark_contract.json'
d=json.loads(p.read_text(),object_pairs_hook=pairs_unique);issues=[];count=0
for section,values in d.items():
 if section=='_sources':continue
 for name,entry in values.items():
  count+=1;path=section+'.'+name
  if entry.get('default') is None:issues.append(path+': OPEN_VALUE')
  s=entry.get('source',{})
  if not s.get('reason') or not s.get('ids') or any(i not in d['_sources'] for i in s.get('ids',[])):issues.append(path+': MISSING_SOURCE')
print('\n'.join(issues));print(f'Checked {count} contract settings; {len(issues)} open/issues. This file is not a runnable training config.')
sys.exit(1 if issues else 0)
