from pathlib import Path
import hashlib,json,shutil,zipfile,subprocess,sys
root=Path('outputs/g5-week2-harness').resolve();team=root/'teams/05-architecture';ev=team/'results/harness_week2';lead=Path('D:/github_repos/shivanshu/era-v5-lab/teams/05-architecture')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
originals=[]
for f in lead.rglob('*'):
 if f.is_file() and '__pycache__' not in f.parts:
  rel=f.relative_to(lead);originals.append({'file':str(rel).replace('\\','/'),'unchanged':(team/rel).exists() and sha(f)==sha(team/rel)})
assert all(x['unchanged'] for x in originals)
(ev/'accepted_files_unchanged.json').write_text(json.dumps(originals,indent=2),encoding='utf8')
legacy=subprocess.run([sys.executable,str(team/'harness/check_config.py'),str(team/'configs/config_v0.yaml')],capture_output=True,text=True)
(ev/'accepted_config_check.txt').write_text(legacy.stdout+legacy.stderr,encoding='utf8');assert legacy.returncode==0
build=root/'local_artifacts/artifact_build.json';shutil.copy2(build,ev/'artifact_build_provenance.json')
(team/'docs/HARNESS_REVIEW_CHECKLIST.md').write_text('''# Owner review before PR

1. Read configs/week2/t1.yaml and smoke_resolution.yaml: fixed sizes versus provisional choices.
2. Read artifacts.py: v0 hash and G4 raw-table binding; understand why baseline rows cannot be relabelled.
3. Follow one short document through data.py: BOS context, next-token targets, window boundary, padding and bytes.
4. Verify BPB on the uniform-vocabulary test: NLL and UTF-8 bytes, not token count alone.
5. Trace hidden -> vocabulary logits -> CE in model.py. Explain both head modes and why tying remains provisional.
6. Inspect selected-token dispatch and its dense-reference output/gradient test.
7. Understand CLI resolution/arm merging; changing G6 base.yaml cannot alter this native model.
8. Reproduce a fresh seed pair and inspect model hashes, not timing rows.
9. Read OPEN_ITEMS and distinguish synthetic smoke text from the final cleared holdout.
10. Review every new file before attaching your name; this candidate was prepared with Codex assistance.

No source is pushed or merged by this package. The lead owns baseline decisions;
this harness is an implementation proposal with evidence and explicit limitations.
''',encoding='utf8')
status={'date_ist':'2026-11-01','baseline_commit':'5730f972c614619206359937c9befbacb3cb4af6','unit_tests':34,'unit_test_skips':0,'accepted_source_files_unchanged':True,'accepted_config_errors':0,'real_tokenizer_v0_sha256':'2de039f20d17afd17615095c406c43087359673b767ed0fe2c480b995f2af8e5','artifact_origin':'Locally rebuilt using G3/G4 provider builders; needs counterpart acknowledgement','verification':json.loads((ev/'determinism.json').read_text()),'g4_reference':json.loads((ev/'g4_reference_comparison.json').read_text()),'t1_full_context_smoke_exit_code':json.loads((ev/'t1_full_context_command.json').read_text())['exit_code'],'not_completed':['Lead approval of baseline/head/scoring choices','Real person2 heldout and full G9 check evidence','G8 external writer integration','T2/T3 full-context GPU execution','Muon and alternative attention backends','Any actual Week2 ablation or quality claim']}
(ev/'verification_summary.json').write_text(json.dumps(status,indent=2),encoding='utf8')
# The PR overlay contains additions only; no baseline copies, G6 context or binary artifacts.
paths=[]
for d in ['harness/week2','configs/week2','tests','docs','results/harness_week2']:
 paths.extend(f for f in (team/d).rglob('*') if f.is_file() and '__pycache__' not in f.parts)
paths.extend(team/x for x in ['harness/train_week2.py','harness/check_week2.py','harness/requirements-week2.txt','harness/prepare_week2_data.py','harness/verify_week2_data.py'])
paths=sorted(set(paths));violations=[]
for f in paths:
 if f.stat().st_size>5*1024*1024:violations.append(str(f)+' size')
 if f.suffix in ['.pt','.bin','.safetensors','.zip','.gz','.tar','.arrow','.parquet','.zst']:violations.append(str(f)+' extension')
 assert not (lead/f.relative_to(team)).exists(),str(f)+' would replace existing source'
assert not violations
(root/'PR_FILES.txt').write_text('\n'.join(str(f.relative_to(root)).replace('\\','/') for f in paths)+'\n',encoding='utf8')
(root/'README.md').write_text('''# G5 Week-2 harness PR candidate

Prepared from lead checkout 5730f97; accepted files unchanged. Start with
teams/05-architecture/docs/HARNESS_WEEK2.md and HARNESS_OPEN_ITEMS.md.

Only PR_FILES.txt entries belong in the proposed PR. The local working folder also
contains unchanged lead files, G6 config context, caches and smoke artifacts; do
NOT copy the whole working folder into Git. The ZIP is an additions-only overlay.

Verified: 34 tests, CPU/GPU repeatability, CPU checkpoint/resume, real G3/G4 v0
artifacts, and one T1 1024-context GPU update. Earlier runtime evidence used an untied smoke head; select configs/week2/tied_ke_resolution.yaml for the user-requested tied-KE development path. That tied full-vocabulary runtime is not yet verified. The earlier smoke head was explicitly untied and
unapproved; this is not an approved tied-baseline result. T2/T3 meta/config checks
are not full training. See evidence summary for exact scope.

No experiment sweep, real heldout result, external G8 integration, commit or push
has been performed. Resolve the documented owner dependencies before quality runs.
''',encoding='utf8')
(root/'PR_DESCRIPTION.md').write_text('''# G5: add Week-2 real-artifact harness and held-out BPB

Adds a G5-owned native harness for tokenizer v0 and G4 raw-byte tables, GQA/RoPE,
SwiGLU routed/shared experts, exact T1/T2/T3 profiles and heldout BPB. Existing
Week-1 source and lead arm files are untouched. Lead arm LR/expert changes are
translated without inheriting G6's changing defaults.

Pending baseline choices remain explicit and block result-bearing runs. Smoke
resolution is unapproved and labelled; it does not resolve the tying/EXP-5 design.

Validation: 34 tests; real-artifact T1 CPU/GPU repeated traces and model hashes;
CPU resume equality; one full-context T1 GPU update; G4 FP64 output/gradient
comparison; T2/T3 meta construction and profile preflight. No full T2/T3 training,
external G8 integration, real holdout or completed ablation is claimed.

See docs/HARNESS_WEEK2.md, docs/HARNESS_OPEN_ITEMS.md and results/harness_week2.
This is a candidate for lead review, prepared with Codex assistance.
''',encoding='utf8')
archive=root.parent/'g5-week2-harness-pr.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
 for f in paths:z.write(f,f.relative_to(root))
 for f in ['README.md','PR_DESCRIPTION.md','PR_FILES.txt']:z.write(root/f,f)
print(json.dumps({'archive':str(archive),'new_repository_files':len(paths),'archive_bytes':archive.stat().st_size,'accepted_files_preserved':len(originals),'legacy_checker':legacy.stdout.strip(),'path_size_extension_violations':violations},indent=2))
