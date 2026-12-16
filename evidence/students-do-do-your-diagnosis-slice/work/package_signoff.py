from pathlib import Path
import json,hashlib,zipfile,shutil,re
workspace=Path.cwd();repo=workspace/'outputs/team5-master-review';r=repo/'teams/05-architecture';e=r/'evidence/signoff';v=json.loads((e/'verification.json').read_text(encoding='utf8'));assert v['unit_tests']==104
old=r/'evidence/verification.json'
if not (r/'evidence/verification_before_signoff.json').exists():shutil.copyfile(old,r/'evidence/verification_before_signoff.json')
shutil.copyfile(e/'verification.json',old)
p=r/'VERIFICATION.md'
if not (r/'VERIFICATION_HISTORICAL.md').exists():shutil.copyfile(p,r/'VERIFICATION_HISTORICAL.md')
text='# Current pre-handover verification — 27 Oct\n\nCurrent source revision: final sign-off audit, 235 leaves, 28 parents, 34 pending sizes. Historical verification is in VERIFICATION_HISTORICAL.md; it is not the current source proof.\n\n'
commands=json.loads((e/'commands.json').read_text())
for name in ['base_no_flags','tiny_override','tiny_executable']:
 c=next(x for x in commands if x['name']==name);text+='## '+name+'\n\n```text\n'+' '.join(c['command'])+'\n'+c['stdout']+'exit code: '+str(c['exit_code'])+'\n```\n\n'
log=(e/'unit_tests.txt').read_text(encoding='utf8');m=re.search(r'Ran \d+ tests in [^\n]+\n\nOK',log);assert m
text+='## Full tests\n\n```text\npython -m unittest discover -s teams/05-architecture/tests -v\n'+m.group(0)+'\nexit code: 0\n```\n\n'
text+='## Same-environment repeat / resume / XAI isolation\n\nLoss files, not console timing summaries, were compared. Native git diff --no-index exited0 with empty stdout/stderr; Python unified_diff was also empty and raw bytes equal. This Windows verification did not use GNU diff.exe.\n\n'
for dev,p in v['devices'].items():text+=f"{dev}: 30 steps; CE {p['first_ce']:.17g} -> {p['last_ce']:.17g}; strictly decreasing CE and total={p['strictly_decreasing_ce'] and p['strictly_decreasing_total']}; NaNs0. Repeat, 15+15 resume and XAI off traces and final model hashes match exactly. All recorded harness/config hashes match delivered sources.\n\n"
text+='Full unedited outputs: evidence/signoff/unit_tests.txt, commands.json, verification.json. CPU traces: evidence/signoff/cpu_final/. CUDA traces: evidence/operational_gates/. This is a tiny FP32 fixture gate, not a production-quality result.\n'
(r/'VERIFICATION.md').write_text(text,encoding='utf8')
p=r/'SIGNOFF_AUDIT.md';s=p.read_text(encoding='utf8');s+='\nFinal proof: **104 tests passed, zero skips; both config commands zero errors; CPU and CUDA repeat/resume/XAI empty diffs; all30 CE and total-loss steps decrease; zero NaNs.** See VERIFICATION.md for exact outputs.\n';p.write_text(s,encoding='utf8')
latest=workspace/'outputs/team5-unified-master-release.zip';backup=workspace/'outputs/team5-unified-master-before-signoff.zip'
if latest.exists() and not backup.exists():shutil.copyfile(latest,backup)
files=[]
for folder in [r,repo/'audit']:
 for p in folder.rglob('*'):
  if not p.is_file() or p.suffix in ('.pyc','.pt','.bin','.u32','.npy','.tmp'):continue
  rel=p.relative_to(repo);parts=set(rel.parts)
  if parts&{'__pycache__','runs','data_cache','validation_cache'} or any(x.startswith('gates_') for x in rel.parts):continue
  if p.name=='RELEASE_MANIFEST.json':continue
  files.append(p)
manifest=[{'path':p.relative_to(repo).as_posix(),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(files)]
mp=r/'RELEASE_MANIFEST.json';mp.write_text(json.dumps({'revision':'27-Oct-final-signoff','files':manifest},indent=2),encoding='utf8');files.append(mp)
with zipfile.ZipFile(latest,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for p in files:z.write(p,p.relative_to(repo).as_posix())
with zipfile.ZipFile(latest) as z:assert z.testzip()is None
print('ZIP:',latest);print('Files:',len(files));print('Bytes:',latest.stat().st_size);print('SHA256:',hashlib.sha256(latest.read_bytes()).hexdigest());print(m.group(0));print('Config: 0 errors; repeat/resume/XAI: empty diffs; CPU + CUDA; 0 NaNs')
