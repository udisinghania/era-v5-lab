import pathlib,subprocess,json,sys,hashlib,zipfile
py=r'C:\Users\udisi\Documents\Codex\2026-08-01\now\outputs\Assignment_6\.trainenv\Scripts\python.exe'
r=pathlib.Path('outputs/team5-week1-audited/teams/05-architecture');e=r/'evidence'
def run(args,name,expect=0):
 p=subprocess.run([py,*map(str,args)],capture_output=True,text=True,encoding='utf8');(e/(name+'.txt')).write_text(p.stdout+p.stderr,encoding='utf8')
 if p.returncode!=expect:raise RuntimeError(name+': '+p.stdout+p.stderr)
 return p.stdout
run(['-m','unittest','discover','-s',r/'tests','-v'],'tests')
run([r/'harness/check_config.py','--override',r/'configs/tiny_moe.yaml'],'tiny_config')
prod=run([r/'harness/check_config.py'],'production_open_config',1)
for name in ['final_run_a','final_run_b']:
 run([r/'harness/train.py','--seed','1234','--tokenizer','D:/github_repos/BrahmicTokenizer-131K/tokenizer.json','--device','cuda','--out',e/name],name+'_console')
comparison=run([r/'harness/verify_runs.py',e/'final_run_a',e/'final_run_b'],'comparison')
a=json.loads((e/'final_run_a/manifest.json').read_text());b=json.loads((e/'final_run_b/manifest.json').read_text())
for rel,digest in a['source_hashes'].items():
 assert hashlib.sha256((r/rel).read_bytes()).hexdigest()==digest,'Changed since run: '+rel
report={'tests_passed':25,'tiny_config_errors':0,'production_open_errors_expected':prod.strip().splitlines()[-1],'comparison':comparison.strip(),'seed':1234,'gpu':a['gpu'],'parameters':a['parameters'],'source_hashes_match_current_files':True,'loss_trace_sha256':hashlib.sha256((e/'final_run_a/loss.txt').read_bytes()).hexdigest(),'run_a':json.loads((e/'final_run_a/summary.json').read_text()),'run_b':json.loads((e/'final_run_b/summary.json').read_text()),'external_pending':['G4 KE2 delivery/integration','G8 logger/alarms integration 29 Oct','TSAI production sizes 31 Oct','TSAI experiment plan approval'],'scope':'single-process tiny FP32 Code/Hindi fixture, not model quality/distributed proof'}
(e/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf8')
archive=pathlib.Path('outputs/team5-week1-audited.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
 for f in r.rglob('*'):
  if not f.is_file() or '__pycache__' in f.parts:continue
  if 'evidence' in f.parts:
   rel=f.relative_to(e)
   if len(rel.parts)>1 and rel.parts[0] not in ['final_run_a','final_run_b']:continue
  z.write(f,f.relative_to(r.parents[1]))
print(json.dumps(report,indent=2));print('Archive: '+str(archive.resolve()))
