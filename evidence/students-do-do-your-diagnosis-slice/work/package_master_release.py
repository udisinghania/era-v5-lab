from pathlib import Path
import json,re,subprocess,hashlib,zipfile,os
repo=Path('outputs/team5-master-review').resolve();root=repo/'teams/05-architecture';e=root/'evidence';audit=repo/'audit/g5-master-2026-10-27'
proof=json.loads((e/'verification.json').read_text())
assert proof['unit_tests']==82 and proof['skipped_tests']==0 and proof['source_hashes_match']
for device in ['cpu','cuda']:assert all(proof['devices'][device][k] for k in ['seed_repeat_empty_diff','resume_15_plus_15_empty_diff','xai_on_off_empty_diff','all_30_fixture_ce_steps_strictly_decrease'])
# Never modify an original teammate file or rewrite its history.
changed=subprocess.check_output(['git','-C',str(repo),'diff','--name-only','--','Udit','deepjyotisaha','revantg','shivman'],text=True)
assert not changed.strip(),changed
commands=json.loads((e/'terminal_commands.json').read_text())
text='# Executed master verification — 27 Oct 2026\n\nSnapshot upstream: 13bd540944a58b55c936d400d70120f958a38802. PyTorch2.5.1, Windows, RTX3070 Laptop GPU8GiB. Same-device comparisons only; CPU/CUDA are not expected to match one another.\n\n'
for name in ['handover_default','tiny_executable','strict_production_pending']:
 item=next(x for x in commands if x['name']==name)
 text+='## '+name+'\n\n```text\n'+' '.join(item['command'])+'\n'+item['stdout']+item['stderr']+f'Exit code: {item["exit_code"]}\n```\n\n'
unit=next(x for x in commands if x['name']=='unit_tests');tail=(unit['stdout']+unit['stderr']).splitlines()[-5:]
text+='## Full unittest discovery\n\n```text\npython -m unittest discover -s teams/05-architecture/tests -v\n'+'\n'.join(tail)+'\n```\n\nFull raw output: evidence/unit_tests.txt (no test skips).\n\n'
for device in ['cpu','cuda']:
 d=proof['devices'][device]
 text+='## '+device+' fresh-process gates\n\n```text\ngit diff --no-index -- run1.log run2.log\n# stdout is completely empty; exit code 0\n'+f'30 fixture CE updates strictly decrease: True\nNaNs: {d["nan_count"]}\nSeed repeat: EMPTY DIFF\nCheckpoint15+15: EMPTY DIFF\nXAI on/off: EMPTY DIFF\nFinal state hashes identical: True\nFirst CE: {d["first_ce"]}\nLast CE: {d["last_ce"]}\n```\n\n'
text+='Exact raw-byte equality, Python unified_diff and native git diff --no-index were verified for CE and total-loss files for every pair, producing no diff and exit0. The installed MSYS GNU diff could not start because Windows blocked its named-object access; no claim of executing that binary successfully is made. On Linux the documented diff -u commands check these same byte-identical files. Exact native diff commands/results are in evidence/diff_commands.json. Logs are copied into evidence/cpu_gates/run1.log and run2.log and evidence/operational_gates/run1.log and run2.log. Numerical/state comparisons are also asserted in verification.json. Optional selected-slot dispatch CUDA training repeats matched exactly. Decimal/hex traces are round-trip exact. The no-tokenizer/no-config/no-output CPU CLI also completed.\n\nSource hashes recorded by all master gate runs match final harness/config files. No original teammate file changed. No G4 implementation, production size approval, trained SAE or merged Linux distributed-kernel certification is implied. Proposed experiment costs are not measured results.\n'
(root/'VERIFICATION.md').write_text(text,encoding='utf8')
# Keep meaningful portable evidence, not caches/weights/temporary trials or entire synthetic fixture datasets.
def include(p):
 rel=p.relative_to(repo)
 if '.git' in rel.parts or '__pycache__' in rel.parts:return False
 if p.suffix in ('.pt','.pyc','.bin','.npy','.u32','.tmp'):return False
 if any(x in rel.parts for x in ['data_cache','validation_cache','fixtures','runs','first_smoke']):return False
 if any(x.startswith('gates_') for x in rel.parts):return False
 if 'evidence' in rel.parts and p.name in ['frontier_first_check.txt','master_first_check.txt']:return False
 return True
paths=[]
for folder in [root,audit]:paths += [p for p in folder.rglob('*') if p.is_file() and include(p)]
paths += [repo/'README.md',repo/'LICENSE',repo/'.gitignore']
manifest={str(p.relative_to(repo)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
(root/'RELEASE_MANIFEST.json').write_text(json.dumps(manifest,indent=2),encoding='utf8');paths.append(root/'RELEASE_MANIFEST.json')
archive=repo.parent/'team5-unified-master-release.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
 for p in paths:z.write(p,p.relative_to(repo))
with zipfile.ZipFile(archive) as z:
 assert z.testzip() is None
 assert 'teams/05-architecture/configs/config_v0.yaml' in z.namelist()
print(json.dumps(dict(zip=str(archive),bytes=archive.stat().st_size,files=len(paths),sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),verification=proof),indent=2))
