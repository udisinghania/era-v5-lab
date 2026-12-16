import pathlib,subprocess,json,hashlib,ast,datetime,urllib.request,csv,zipfile
r=pathlib.Path('outputs/team5-master-review').resolve();a=r/'audit/g5-master-2026-10-27';a.mkdir(parents=True,exist_ok=True)
def git(*args):return subprocess.check_output(['git','-C',str(r),*args],text=True,encoding='utf8')
for name,args in [('branches',['branch','-a']),('tags',['tag','-n']),('history',['log','--all','--graph','--oneline','--stat']),('authors',['log','--all','--format=%h | %an | %s'])]:
 (a/(name+'.txt')).write_text(git(*args),encoding='utf8')
metadata={}
for kind in ['pulls?state=all&per_page=100','branches?per_page=100','tags?per_page=100']:
 req=urllib.request.Request('https://api.github.com/repos/udisinghania/ERA_V5_Architecture/'+kind,headers={'User-Agent':'G5-Audit'})
 with urllib.request.urlopen(req) as response:metadata[kind]=json.load(response)
metadata.update(snapshot_commit=git('rev-parse','HEAD').strip(),retrieved_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
(a/'github_metadata.json').write_text(json.dumps(metadata,indent=2))
files=git('ls-files').splitlines();inventory=[]
for name in files:
 path=r/name;raw=path.read_bytes();suffix=path.suffix.lower();record=dict(path=name,owner=name.split('/')[0] if '/' in name else 'repository',bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
 if suffix in ['.py','.md','.yaml','.json','.jsonl','.txt','.tsv','.html','.ipynb'] or path.name in ['LICENSE','.gitignore']:
  text=raw.decode('utf-8-sig');record['lines']=len(text.splitlines());record['read_status']='complete text read'
  if suffix=='.py':
   try:
    tree=ast.parse(text);record['definitions']=[node.name for node in ast.walk(tree) if isinstance(node,(ast.FunctionDef,ast.ClassDef))]
    record['imports']=[ast.unparse(node) for node in ast.walk(tree) if isinstance(node,(ast.Import,ast.ImportFrom))]
   except Exception as e:record['parse_error']=str(e)
  if suffix in ['.json','.jsonl','.ipynb']:
   try:
    data=[json.loads(v) for v in text.splitlines() if v.strip()] if suffix=='.jsonl' else json.loads(text)
    record['json_records']=len(data) if isinstance(data,list) else None
    if suffix=='.ipynb':
     record['notebook_cells']=len(data['cells']);record['notebook_output_blocks']=sum(len(c.get('outputs',[])) for c in data['cells'])
     record['notebook_error_blocks']=sum(o.get('output_type')=='error' for c in data['cells'] for o in c.get('outputs',[]))
   except Exception as e:record['parse_error']=str(e)
  record['v4_mentions']=sum('v4' in l.lower() for l in text.splitlines()) if suffix in ('.py','.md','.yaml') else 0
 elif suffix=='.zip':
  with zipfile.ZipFile(path) as z:record['archive_entries']=z.namelist();record['archive_crc_ok']=z.testzip() is None
 else:record['read_status']='binary hashed (not executed)'
 if '/configs/' in name:record['role']='D1 configuration / override'
 elif '/harness/check_config.py' in name or any(s in name for s in ['schema_fields','source_audit','configlib.py','harness/config.py','pending_size_fields']):record['role']='D2 checker/schema/config loader'
 elif '/harness/' in name:record['role']='D3 harness/model/optimizer/data/metrics'
 elif '/experiments/' in name:record['role']='D4 experiment plan'
 elif '/results/' in name or '/evidence/' in name:record['role']='Recorded evidence; analyze separately from current reruns'
 elif '/tests/' in name:record['role']='Automated test'
 elif '/references/' in name:record['role']='External-model reference; not implementation or validated provenance'
 elif '/kaggle/' in name:record['role']='Kaggle notebook/artifact/documentation'
 elif '/third_party/' in name or '/vendor/' in name:record['role']='Vendored dependency/license'
 else:record['role']='Documentation/license/display/tooling'
 inventory.append(record)
(a/'file_inventory.json').write_text(json.dumps(inventory,indent=2),encoding='utf8')
with (a/'file_inventory.csv').open('w',newline='',encoding='utf8') as f:
 w=csv.DictWriter(f,fieldnames=['path','owner','role','bytes','sha256']);w.writeheader();w.writerows({k:row[k] for k in w.fieldnames} for row in inventory)
# Inventory every historical core-file revision; no duplicate branch names invented.
variants=[]
for owner in ['Udit','deepjyotisaha','revantg','shivman']:
 for commit in git('log','--format=%H','--',owner).splitlines():
  for path in git('ls-tree','-r','--name-only',commit,'--',owner).splitlines():
   if path.endswith(('config_v0.yaml','config_small.yaml','check_config.py','train.py','model.py','optim.py','optimizers.py','plan_v0.md','metrics_contract_g8.md')):
    blob=subprocess.check_output(['git','-C',str(r),'show',commit+':'+path])
    variants.append(dict(commit=commit,path=path,sha256=hashlib.sha256(blob).hexdigest()))
(a/'historical_core_variants.json').write_text(json.dumps(variants,indent=2))
# Compare exact local reference to repo Udit implementation.
local=pathlib.Path('outputs/team5-week1-audited-v3-attention/teams/05-architecture');matches=[]
for path in local.rglob('*'):
 if path.is_file() and '__pycache__' not in path.parts:
  target=r/'Udit'/path.relative_to(local)
  matches.append(dict(path=str(path.relative_to(local)),present=target.exists(),identical=target.exists() and path.read_bytes()==target.read_bytes()))
(a/'local_reference_comparison.json').write_text(json.dumps(matches,indent=2))
print('Tracked files fully inventoried:',len(inventory));print('History records:',len(variants));print('Local comparison:',sum(x['identical'] for x in matches),'identical;',sum(not x['present'] for x in matches),'absent')
print('Local v3_2 label: no separately named v3_2 directory exists in workspace; audited v3-attention used as explicit baseline')
