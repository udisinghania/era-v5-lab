import hashlib,json,pathlib,re,subprocess,zipfile
py=r'C:\Users\udisi\Documents\Codex\2026-08-01\now\outputs\Assignment_6\.trainenv\Scripts\python.exe';r=pathlib.Path('outputs/team5-week1-audited-v3/teams/05-architecture');e=r/'evidence'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
old=pathlib.Path('outputs/team5-week1-audited-v2/teams/05-architecture');old_hashes={str(f):sha(f) for f in old.rglob('*') if f.is_file() and '__pycache__' not in f.parts}
def run(args,name,expect=0):
 result=subprocess.run([py,*map(str,args)],capture_output=True,text=True,encoding='utf8');(e/(name+'.txt')).write_text(result.stdout+result.stderr,encoding='utf8')
 if result.returncode!=expect:raise RuntimeError(name+': '+result.stdout+result.stderr)
 print(name+': PASS',flush=True);return result.stdout+result.stderr
run([r/'harness/check_config.py','--override',r/'configs/tiny_moe.yaml'],'tiny_config')
run([r/'harness/check_config.py','--allow-open-production-sizes'],'g7_handoff')
run([r/'harness/check_config.py'],'strict_production_pending',1)
log=run(['-m','unittest','discover','-s',r/'tests','-v'],'tests');count=int(re.search(r'Ran (\d+) tests',log).group(1));assert 'skipped' not in log.lower()
gates=e/'operational_gates';a=gates/'full_a';b=gates/'full_b';off=gates/'xai_off';resumed=gates/'resumed'
for other in [b,off,resumed]:
 assert (a/'loss.txt').read_bytes()==(other/'loss.txt').read_bytes();assert (a/'total_loss.txt').read_bytes()==(other/'total_loss.txt').read_bytes()
 summaries={name:json.loads((gates/name/'summary.json').read_text()) for name in ['full_a','full_b','xai_off','resumed']}
 assert summaries['full_a']['final_model_sha256']==json.loads((other/'summary.json').read_text())['final_model_sha256']
for name in ['full_a','full_b','xai_off','resumed']:
 folder=gates/name;manifest=json.loads((folder/'manifest.json').read_text())
 for path,digest in manifest['source_hashes'].items():assert sha(r/path)==digest,'Source changed: '+path
 records=[json.loads(line) for line in (folder/'metrics.jsonl').read_text().splitlines()]
 assert len(records)==30 and all(record['curriculum/tokens_per_step']==18 for record in records)
 assert all(y['loss/ce']<x['loss/ce'] for x,y in zip(records,records[1:]));assert all(y['loss/total']<x['loss/total'] for x,y in zip(records,records[1:]))
 assert not (folder/'alarms.jsonl').read_text().strip()
for path,digest in old_hashes.items():assert sha(pathlib.Path(path))==digest,'Original v2 changed'
summary=dict(tests_passed=count,tests_skipped=0,tiny_config_errors=0,g7_handoff_errors=0,pending_production_fields=23,source_hashes_match=True,original_v2_unchanged=True,fixture=summaries['full_a'],seed_repeat_empty_diff=True,xai_toggle_empty_diff=True,resume_15_plus_15_empty_diff=True,all_final_tensor_hashes_identical=True,ce_and_total_loss_strictly_decrease_all_30_steps=True,valid_tokens_per_step=18,loss_trace_sha256=sha(a/'loss.txt'),scope='Single-process FP32 tiny reference; G4 provider/distributed runtime and empirical muP transfer pending')
(e/'verification.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
archive=pathlib.Path('outputs/team5-week1-audited-v3.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
 for file in r.rglob('*'):
  if not file.is_file() or '__pycache__' in file.parts or file.suffix in ('.pt','.tmp') or 'data_cache' in file.parts or 'validation_cache' in file.parts:continue
  if 'evidence' in file.parts:
   rel=file.relative_to(e)
   if len(rel.parts)>1 and rel.parts[0]!='operational_gates':continue
  z.write(file,file.relative_to(r.parents[1]))
print(json.dumps(summary,indent=2));print(str(archive.resolve()))
