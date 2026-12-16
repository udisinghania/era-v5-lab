from pathlib import Path
import shutil,json,hashlib,zipfile

checkout=Path('D:/github_repos/era-v5-lab/teams/05-architecture')
lead=Path('D:/github_repos/shivanshu/era-v5-lab/teams/05-architecture')
out=Path('outputs/g5-week2-harness-final-pr188')
team=out/'teams/05-architecture'
prior=Path('outputs/g5-week2-harness-submission/teams/05-architecture')
paths=[]
for p in prior.rglob('*'):
    if not p.is_file():continue
    rel=p.relative_to(prior).as_posix().replace('configs/week2/smoke_resolution.yaml','configs/small/smoke_resolution.yaml').replace('configs/week2/','configs/')
    src=checkout/rel
    if not src.exists():raise RuntimeError('Missing checkout addition: '+rel)
    dst=team/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst);paths.append(rel)

for rel in paths:
    p=team/rel
    if p.suffix not in ['.py','.md','.yaml','.json']:continue
    s=p.read_text(encoding='utf8')
    s=s.replace('configs/week2/smoke_resolution.yaml','configs/small/smoke_resolution.yaml').replace('configs/week2/runtime.yaml','configs/runtime.yaml').replace('configs/week2/open_choices.json','configs/open_choices.json')
    s=s.replace('"baseline_commit":"5730f972c614619206359937c9befbacb3cb4af6"','"baseline_commit":cfg["provenance"]["lead_snapshot"]')
    if rel=='harness/week2/config.py':s=s.replace('team = runtime_path.parents[2]','team = runtime_path.parents[1]')
    if rel=='tests/test_week2_model.py':
        s=s.replace('shutil.copytree(TEAM/"configs/week2",team/"configs/week2")', '''(team/"configs/small").mkdir(parents=True,exist_ok=True)
        shutil.copy2(TEAM/"configs/runtime.yaml",team/"configs/runtime.yaml")
        shutil.copy2(TEAM/"configs/open_choices.json",team/"configs/open_choices.json")
        shutil.copy2(TEAM/"configs/small/smoke_resolution.yaml",team/"configs/small/smoke_resolution.yaml")''')
    p.write_text(s,encoding='utf8')

doc=team/'docs/HARNESS_WEEK2.md'
s=doc.read_text();s+='''
## Merge dependency

Merge after PR #188. The runtime plan fingerprint and explicit arm pins were reviewed against lead commit d15edd8. This PR does not edit arm files or plan_v1.md. Checks against older main intentionally fail the plan-identity guard. After #188 merges, rerun the tests and preflight on the actual combined branch. The current verification stages this overlay onto the lead snapshot, not onto older main.
''';doc.write_text(s,encoding='utf8')

stage=Path('outputs/g5-week2-final-pr188-verification/teams/05-architecture')
shutil.copytree(lead,stage,dirs_exist_ok=True)
shutil.copytree(team,stage,dirs_exist_ok=True)
(out/'PR_DESCRIPTION.md').write_text('''# G5: Week-2 native harness and held-out BPB

**Depends on PR #188. Please merge after #188.**

Adds tokenizer-v0/raw-table validation, deterministic data batching, native GQA/RoPE/SwiGLU MoE, provisional projected-KE tying, held-out BPB, checkpoint/resume support, focused tests and one guide. Preserves existing Week-1 code and all lead-owned arms/plans. Config paths use configs/runtime.yaml, configs/small/smoke_resolution.yaml and configs/open_choices.json. Run metadata takes the lead snapshot from resolved provenance.

- [x] G3 v0 hash matches the repository checksum.
- [x] Dependency and provisional choices documented.
- [ ] Verify combined branch after #188 merges.
- [ ] Fresh T1 training/repeatability and checkpoint-resume execution.
- [ ] Official heldout/G9 evidence and G4-shipped table integration.
- [ ] Agree precise KE tying, RoPE theta, bias/normalization choices; integrate G8 writer.

No quality results, Muon backend, alternate attention or distributed execution are claimed. Review as a draft integration PR.
''',encoding='utf8')

# Transfer only the 16 additions; no lead-owned files are included.
with zipfile.ZipFile(out.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
    for rel in sorted(paths):z.write(team/rel,'teams/05-architecture/'+rel)
print(json.dumps({'folder':str(out.resolve()),'archive':str(out.with_suffix('.zip').resolve()),'files':len(paths),'verification_stage':str(stage.resolve())},indent=2))
