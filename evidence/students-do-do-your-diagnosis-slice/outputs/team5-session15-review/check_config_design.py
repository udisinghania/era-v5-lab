"""Audit a non-executable, source-preserving V5 design proposal.
Exit 0: all values specified; 1: explicit open values; 2: invalid provenance/structure.
This does not load models or implement any pending feature.
"""
import json,pathlib,sys
ROOT=pathlib.Path(__file__).resolve().parent
p=pathlib.Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'config.json'
d=json.loads(p.read_text(encoding='utf-8'));rows=[];errors=[]
def walk(obj,prefix=''):
 if not isinstance(obj,dict):errors.append(prefix+': expected object');return
 if 'default' in obj:
  source=obj.get('source',{});ids=source.get('ids',[])
  if not ids or any(i not in d['_sources'] for i in ids) or not source.get('reason'):errors.append(prefix+': MISSING_SOURCE')
  if not obj.get('implementation') or not obj.get('decision_status'):errors.append(prefix+': missing implementation/decision status')
  v=obj['default'];missing=v is None or isinstance(v,str) and not v.strip() or isinstance(v,(dict,list)) and not v
  rows.append(dict(setting=prefix,missing_value=missing,implementation=obj.get('implementation'),decision_status=obj.get('decision_status')));return
 for k,v in obj.items():walk(v,prefix+'.'+k if prefix else k)
for k,v in d.items():
 if not k.startswith('_'):walk(v,k)
for k,v in d['_sources'].items():
 if not v.get('authority') or not v.get('reference'):errors.append('_sources.'+k+': missing authority/reference')
if d.get('_meta',{}).get('execution_allowed') is not False:errors.append('Design proposal must be non-executable')
opened=[r for r in rows if r['missing_value']]
report=dict(status='INVALID' if errors else 'DESIGN_WITH_OPEN_VALUES' if opened else 'DESIGN_VALUES_FILLED',execution_allowed=False,settings=len(rows),source_or_structure_errors=errors,open_values=len(opened),pending_implementation=sum(r['implementation']=='not_implemented' for r in rows),settings_report=rows)
(ROOT/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='settings_report'},indent=2))
sys.exit(2 if errors else 1 if opened else 0)
