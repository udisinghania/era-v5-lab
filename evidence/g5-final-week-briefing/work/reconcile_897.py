"""Reconcile the exact uploaded G5 sources; preserve originals and record provenance."""
import ast
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

ROOT=Path(__file__).resolve().parents[1]
REPO=Path('D:/github_repos/era-v5-lab')
OUT=ROOT/'outputs'
def sha(data):return hashlib.sha256(data).hexdigest()

if subprocess.check_output(['git','branch','--show-current'],cwd=REPO,text=True).strip()!='g5-lab5-growth-approach':
    raise RuntimeError('Unexpected target branch')
notebook=json.loads((OUT/'g5-dt3-growth-t4.ipynb').read_text(encoding='utf8'))
tree=ast.parse(''.join(notebook['cells'][2]['source']))
overlay=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
             and any(isinstance(t,ast.Name) and t.id=='FILES' for t in n.targets))
sources={}
with zipfile.ZipFile(OUT/'g5-growth-kaggle.zip') as archive:
    for name in archive.namelist():
        rel=name.removeprefix('g5-growth/')
        if (rel.startswith(('teams/05-architecture/harness/','teams/05-architecture/tests/'))
                and rel.endswith(('.py','.md')) and '__pycache__' not in rel):sources[rel]=archive.read(name)
    for rel in ['teams/05-architecture/configs/arms/dryrun2.yaml',
                'teams/05-architecture/configs/arms/router/router_muon.yaml',
                'teams/05-architecture/configs/arms/router/README.md']:
        if 'g5-growth/'+rel in archive.namelist():sources[rel]=archive.read('g5-growth/'+rel)
for rel,content in overlay.items():
    if rel.startswith('teams/05-architecture/'):
        sources[rel]=content.encode('utf8')

stamp=datetime.now().strftime('%Y%m%d-%H%M%S')
backup=OUT/f'897-before-reconcile-{stamp}.zip'
changes=[]
with zipfile.ZipFile(backup,'w',zipfile.ZIP_DEFLATED) as archive:
    for rel,data in sources.items():
        target=REPO/rel
        old=target.read_bytes() if target.exists() else None
        if old is not None and old.replace(b'\r\n',b'\n')==data.replace(b'\r\n',b'\n'):continue
        if old is not None:archive.writestr(rel,old)
        changes.append(dict(path=rel,previous_sha256=sha(old) if old is not None else None,
                            imported_sha256=sha(data),new=old is None))
    archive.writestr('changes.json',json.dumps(changes,indent=2))
    archive.writestr('git-status-before.txt',subprocess.check_output(['git','status','--porcelain=v1','--untracked-files=all'],cwd=REPO))
for change in changes:
    target=REPO/change['path'];target.parent.mkdir(parents=True,exist_ok=True)
    target.write_bytes(sources[change['path']])

growth=REPO/'teams/05-architecture/lab5/growth'
evidence=growth/'evidence/kaggle-screen-v1';evidence.mkdir(parents=True,exist_ok=True)
frozen=Path('C:/Users/udisi/Downloads/frozen-study.txt').read_bytes()
(evidence/'frozen-study.json').write_bytes(frozen)
(evidence/'configuration-audit.json').write_bytes((OUT/'kaggle-frozen-study-audit.json').read_bytes())
report=dict(branch='g5-lab5-growth-approach',backup=str(backup),changes=changes,
    uploaded_zip_sha256=sha((OUT/'g5-growth-kaggle.zip').read_bytes()),
    notebook_sha256=sha((OUT/'g5-dt3-growth-t4.ipynb').read_bytes()),
    scope='G5 sources only. G7 checkpoint implementation and G8 logger were not overwritten. No training, commit or push.',
    pending=['Reconcile G7 upstream #945 and scalar-state support against current main; run complete checkpoint qualification.',
             'Import actual completed Kaggle logs/results when downloaded; configuration is not completion evidence.',
             'Freeze a separate compliant follow-up: each growth step 100M–500M; all model sizes 49M–100M.',
             'Archive and review notebook-only orchestration: 32-update segments, namespace-separated replay and cleanup.'])
(evidence/'source-reconciliation.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
(OUT/'897-source-reconciliation.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
(growth/'KAGGLE_RECONCILIATION.md').write_text('''# Kaggle screening reconciliation into PR #897

The uploaded ZIP and the T4 growth-notebook source overlay were reconciled into
the G5 harness and tests. A pre-edit backup and per-file hashes are recorded in
`evidence/kaggle-screen-v1/source-reconciliation.json`. Existing unchanged code
was retained. The original notebook and frozen run are not modified.

## Integrated

- Frozen stage DAG, per-seed whole-batch token accounting, strict input/code pins,
  verified completion skips, role-checked parent conversion and native resume.
- Prepared shard-window input with BOS/EOS and explicit byte accounting; data-pool
  preparation, dedup/selection receipts and associated tests.
- G5 optimizer baseline from the run package: all 2D matrices on Muon, 0D/1D on
  AdamW, no Muon decay, exact-zero guard and initialized base learning rates.
  These reproduce dependency fixes rather than claim new DT3 inventions.
- Explicit bounded engineering-screening support from the notebook. Scientific
  budget/precision gates are unchanged. Screening output remains quality-ineligible.
- The actual user-supplied Kaggle frozen manifest and configuration audit.

## Important boundaries

The actual run is 24 arms/seeds, 6,416,897 scheduled targets, Torch 2.11.0+cu130,
FP32. The frozen acceptance text incorrectly says BF16; resolved configs are
authoritative and the discrepancy is retained as an erratum. Model totals are
52.63M dense, 52.67M MoE, 73.15M depth-grown and 115.69M expanded. The last exceeds
the brief's 100M ceiling. The 200k-target continuations are screening, not the
required 100M–500M per-growth-step evidence. Do not rewrite those frozen inputs.

G7 `ckpt.py` was deliberately not replaced with the package's local patch. This
branch still needs its checkpoint dependencies reconciled with upstream #945 and
scalar-state fixes before scientific/DCP launches are qualified. The readiness
checker must pass against the selected implementation; missing state is never
silently filled. G6 mixture-loader compatibility remains provisional.

Raw token binaries, tokenizer and byte table are external artifacts, not added
to Git. Their hashes/locations are in the frozen manifest and dataset declaration.
The official heldout file already exists in the repo under heldout_v1/data and
matches the packaged hash; portable package paths differ.

Notebook orchestration (parallel seed processes, bounded checkpoint segments,
isolated recovery-verification namespace and storage cleanup) is still embedded
in the notebook and needs review before becoming a general repository CLI.
Completed Kaggle metrics, summaries, conversion receipts and evidence hashes are
pending download. No training quality or production readiness is claimed here.
''',encoding='utf8')
print(json.dumps(dict(files_imported=len(changes),backup=str(backup)),indent=2))
