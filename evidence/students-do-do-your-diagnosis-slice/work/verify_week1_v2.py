import hashlib,json,pathlib,re,subprocess,zipfile
py=r'C:\Users\udisi\Documents\Codex\2026-08-01\now\outputs\Assignment_6\.trainenv\Scripts\python.exe'
r=pathlib.Path('outputs/team5-week1-audited-v2/teams/05-architecture');e=r/'evidence';old=pathlib.Path('outputs/team5-week1-audited/teams/05-architecture')
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
old_hashes={str(f):sha(f) for f in old.rglob('*') if f.is_file() and '__pycache__' not in f.parts}
def run(args,name,expect=0):
 p=subprocess.run([py,*map(str,args)],capture_output=True,text=True,encoding='utf8');(e/(name+'.txt')).write_text(p.stdout+p.stderr,encoding='utf8')
 if p.returncode!=expect:raise RuntimeError(name+': '+p.stdout+p.stderr)
 print(name+': PASS',flush=True);return p.stdout+p.stderr
checks=run(['-m','unittest','discover','-s',r/'tests','-v'],'tests')
count=int(re.search(r'Ran (\d+) tests',checks).group(1));assert 'skipped' not in checks.lower()
run([r/'harness/check_config.py','--override',r/'configs/tiny_moe.yaml'],'tiny_config')
production=run([r/'harness/check_config.py'],'production_open_config',1)
tokenizer='D:/github_repos/BrahmicTokenizer-131K/tokenizer.json'
for name in ['final_fixture_a','final_fixture_b']:run([r/'harness/train.py','--seed','1234','--tokenizer',tokenizer,'--device','cuda','--out',e/name],name+'_console')
run([r/'harness/verify_runs.py',e/'final_fixture_a',e/'final_fixture_b'],'fixture_comparison')
# A real-data ingestion/repeatability smoke test, not a 100M training run.
override=e/'real_slice_override.yaml';override.write_text((r/'configs/tiny_moe.yaml').read_text(encoding='utf8').replace('training:\n','training:\n  steps: 3 # source: G5 bounded actual-corpus loader verification\n  warmup_steps: 1 # source: G5 3-step loader smoke control\n'),encoding='utf8')
for name in ['real_slice_a','real_slice_b']:
 run([r/'harness/train.py','--seed','1234','--tokenizer',tokenizer,'--device','cuda','--override',override,'--data-path','outputs/team5-pilot-data-v0/train.jsonl.gz','--validation-data-path','outputs/team5-pilot-data-v0/validation.jsonl.gz','--slice-documents','2','--out',e/name],name+'_console')
run([r/'harness/verify_runs.py',e/'real_slice_a',e/'real_slice_b'],'real_slice_comparison')
for folder in ['final_fixture_a','final_fixture_b','real_slice_a','real_slice_b']:
 manifest=json.loads((e/folder/'manifest.json').read_text())
 for rel,digest in manifest['source_hashes'].items():assert sha(r/rel)==digest,'Source changed: '+rel
for f,digest in old_hashes.items():assert sha(pathlib.Path(f))==digest,'Original suite changed: '+f
summary={'tests_passed':count,'tests_skipped':0,'tiny_config_errors':0,'production_open_expected':production.strip().splitlines()[-1],'original_suite_unchanged':True,'source_hashes_match':True,'fixture':json.loads((e/'final_fixture_a/summary.json').read_text()),'actual_dataset_slice':json.loads((e/'real_slice_a/summary.json').read_text()),'fixture_loss_traces_identical':True,'actual_dataset_batches_and_non_timing_metrics_identical':True,'fixture_loss_sha256':sha(e/'final_fixture_a/loss.txt'),'actual_slice_loss_sha256':sha(e/'real_slice_a/loss.txt'),'runtime_scope':'FP32 single process, 14.416M tiny reference; ZeRO-3 contract validated, runtime not implemented/tested','actual_data_scope':'Two documents per split from existing pilot corpus, three updates, no 100M training campaign'}
(e/'verification.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
archive=pathlib.Path('outputs/team5-week1-audited-v2.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
 for f in r.rglob('*'):
  if not f.is_file() or '__pycache__' in f.parts or 'data_cache' in f.parts or 'validation_cache' in f.parts:continue
  if 'evidence' in f.parts:
   rel=f.relative_to(e)
   if len(rel.parts)>1 and rel.parts[0] not in ['final_fixture_a','final_fixture_b','real_slice_a','real_slice_b']:continue
  z.write(f,f.relative_to(r.parents[1]))
print(json.dumps(summary,indent=2));print('Archive: '+str(archive.resolve()))
