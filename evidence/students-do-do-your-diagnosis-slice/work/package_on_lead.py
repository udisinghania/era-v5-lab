from pathlib import Path
import hashlib,json,zipfile,re
root=Path('outputs/g5-week2-harness-on-lead').resolve();team=root/'teams/05-architecture';lead=Path('D:/github_repos/shivanshu/era-v5-lab/teams/05-architecture');ev=team/'results/harness_on_lead'
p=team/'docs/HARNESS_ON_LEAD.md';s=p.read_text();s+='''
## Parameter labels versus implemented tying

Meta construction from canonical arm dimensions gives projected-KE-tied counts
24,526,080 / 169,943,552 / 307,643,520 for T1/T2/T3 with MTP off. These are not
56M/233M/386M labels. Sharing the KE projection removes an independent dense head;
this is why the precise tying formulation needs agreement. Do not resize profiles
to force parameter labels. Actual counts and construction scope are recorded in
profile_construction.json; no full GPU feasibility is inferred.
''';p.write_text(s,encoding='utf8')
unchanged=[]
for f in lead.rglob('*'):
 if f.is_file() and '__pycache__' not in f.parts:
  rel=f.relative_to(lead);copy=team/rel
  assert copy.exists() and hashlib.sha256(copy.read_bytes()).digest()==hashlib.sha256(f.read_bytes()).digest(),str(rel)
  unchanged.append(rel.as_posix())
(ev/'lead_files_unchanged.json').write_text(json.dumps({'lead_snapshot':'d15edd8','unchanged_files':unchanged,'no_lead_file_changes':True},indent=2),encoding='utf8')
log=(ev/'unit_tests.txt').read_text();count=int(re.search(r'Ran (\d+) tests',log).group(1));assert count==52 and '\nOK' in log
assert not any((team/f'configs/week2/{n}.yaml').exists() for n in ['t1','t2','t3'])
paths=[]
for f in team.rglob('*'):
 if not f.is_file() or '__pycache__' in f.parts:continue
 rel=f.relative_to(team)
 if (lead/rel).exists():continue
 assert f.stat().st_size<=5*1024*1024
 assert f.suffix not in ['.pt','.bin','.safetensors','.zip','.gz','.tar','.arrow','.parquet','.zst']
 assert len(rel.parts)>1 or f.suffix=='.md'
 paths.append(f)
paths=sorted(paths)
(root/'PR_FILES.txt').write_text('\n'.join(f.relative_to(root).as_posix() for f in paths)+'\n',encoding='utf8')
(root/'README.md').write_text('''# G5 harness candidate built around the lead's arm configs

This is the new candidate, replacing the earlier duplicate-profile arrangement.
Read teams/05-architecture/docs/HARNESS_ON_LEAD.md and AFTER_LEAD_MERGE.md.

The lead's configs/arms and accepted files are unchanged. The native harness
reads a canonical arm directly with --config. There are no competing T1/T2/T3
size YAML files. Harness-only runtime choices and plan-linked budgets are separate.

52 tests pass, real-v0 artifact preflights pass for all profiles, and the old
Week-1 checker still reports 0 errors. These are adapter/component checks, not
full-vocabulary tied real-data training or a quality result.

PR #180 is merged; the d15edd8 follow-up still needs target-branch reconciliation. Review actual merged main and rerun before opening
this draft PR. Only PR_FILES.txt files belong in the PR. Lead files in the local
working folder are context; the ZIP excludes them, data and large artifacts.
No commit, push or model experiment was performed in this reorganization.
''',encoding='utf8')
(root/'PR_DESCRIPTION.md').write_text('''# Draft: G5 Week-2 harness consuming lead-owned arm configs

Adds a native training/evaluation harness for tokenizer v0, G4 raw tables,
GQA/RoPE/SwiGLU/shared+routed experts and heldout BPB. Accepted Week-1 files and
lead-owned configs/arms/plan are untouched. Sizes and experiment overrides are
resolved from those canonical files rather than duplicated in new profiles.

Harness-only mechanics and plan-linked budgets are separate. The adapter records
source hashes, ignores no unknown arm fields, refuses implicit ratio fallback,
and never inherits G6 implementation defaults. Development choices cannot replace
explicit lead selections. Baseline tying stays enabled; precise KE formulation
and other unresolved choices still require agreement before quality runs.

Verification: 52 tests pass, no skips; real-v0 tokenizer/table preflight for T1/T2/T3;
lead LR-arm resolution and legacy checker pass. Windows/Linux plan line endings
are normalized for portability. Meta construction/counts are recorded. No fresh
full-vocabulary tied training, official holdout result or G8 integration is claimed.

Prepared against d15edd8. Reconcile the d15edd8 follow-up before submission; see
AFTER_LEAD_MERGE.md. Prepared with Codex assistance for owner/lead review.
''',encoding='utf8')
archive=root.with_suffix('.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
 for f in paths:z.write(f,f.relative_to(root))
 for name in ['README.md','PR_DESCRIPTION.md','PR_FILES.txt','BASELINE.json']:z.write(root/name,name)
print(json.dumps({'archive':str(archive),'bytes':archive.stat().st_size,'new_pr_files':len(paths),'unchanged_lead_files':len(unchanged),'tests':count,'duplicate_size_profiles':False},indent=2))

