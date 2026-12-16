import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT/'work/growth-experiment-preflight'
DEST=ROOT/'work/preflight-package-g9-v2/g5-growth-preflight'
DEST.mkdir(parents=True,exist_ok=False)

def copy(source,relative):
    target=DEST/relative;target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source,target)

for folder in ['harness','configs','tests','experiments','lab5/growth']:
    source=REPO/'teams/05-architecture'/folder
    for path in source.rglob('*'):
        if not path.is_file() or '__pycache__' in path.parts:continue
        rel=path.relative_to(REPO)
        if any(part.startswith(('native-pipeline-','preflight-')) for part in rel.parts):continue
        if path.suffix not in {'.py','.yaml','.yml','.md','.json','.txt','.csv'}:continue
        copy(path,rel)
for relative in ['teams/03-tokenizer/counts/p1536_counts.json',
                 'teams/03-tokenizer/counts/p1536_counts_by_source.json',
                 'teams/04-ke2/fixtures/kas_v2/kas_v2_fixture.npz',
                 'teams/04-ke2/fixtures/kas_v2/kas_v2_fixture.json']:
    copy(REPO/relative,relative)
for name,source in [('preflight-128','preflight-fixture-eos-v2'),('preflight-8','preflight-fixture-eos-cpu')]:
    for path in (ROOT/'outputs'/source).rglob('*'):
        if path.is_file():copy(path,Path('data')/name/path.relative_to(ROOT/'outputs'/source))
copy(Path('C:/Users/udisi/Downloads/tokenizer_latest.json'),'artifacts/tokenizer_latest.json')
copy(Path('C:/Users/udisi/Documents/Codex/2026-10-24/students-do-do-your-diagnosis-slice/outputs/g5-week3-p1536/tables/raw_table_P32.npz'),'artifacts/raw_table_P32.npz')
copy(REPO/'teams/05-architecture/lab5/growth/EXPERIMENT_PREFLIGHT.md','README.md')
copy(ROOT/'outputs/g9-evaluation-contract.json','g9-evaluation-contract.json')
for name in ['preflight-source-snapshot.json','preflight-regression-tests-final.txt','native-eos-pipeline-evidence.json',
             'gpu-resume-preflight.json','downloaded-shards-audit.json','shard-metadata-audit.json',
             'math-coverage-dependency.json']:
    copy(ROOT/'outputs'/name,Path('evidence')/name)
profiles={}
for label,directory in [('dense','gpu-dense-preflight-b4'),('upcycle','gpu-upcycle-preflight'),
                        ('depth','gpu-depth-preflight'),('experts','gpu-experts-preflight')]:
    path=ROOT/'outputs'/directory/'preflight.json'
    profiles[label]=json.loads(path.read_text(encoding='utf8'))
    copy(path,Path('evidence')/(label+'-gpu-preflight.json'))
snapshot=json.loads((ROOT/'outputs/preflight-source-snapshot.json').read_text(encoding='utf8'))
original=Path(snapshot['growth_checkout'])
unchanged=all(hashlib.sha256((original/f['path']).read_bytes()).hexdigest()==f['sha256'] for f in snapshot['files'])
unchanged=unchanged and subprocess.check_output(['git','status','--porcelain=v1','--untracked-files=all'],cwd=original,text=True)==snapshot['growth_status_before']
if not unchanged:raise ValueError('Original growth checkout differs from starting snapshot; do not claim isolation verification')
# Verify that the packaged model/trainer sources are the exact ones used on CUDA.
gpu_manifest=json.loads((ROOT/'outputs/gpu-experts-preflight/native/manifest.json').read_text(encoding='utf8'))
for name,want in gpu_manifest['sources'].items():
    source=REPO/'teams/05-architecture/harness'/('' if name=='train_week2.py' else 'week2')/name
    if hashlib.sha256(source.read_bytes()).hexdigest()!=want:raise ValueError('CUDA-tested source changed: '+name)
report=dict(status='ENGINEERING_PREFLIGHT_READY_SCIENTIFIC_LAUNCH_NOT_READY',
    boundary_decision='BOS input and EOS target; EOS contributes zero text bytes; heldout BPB remains text-only',
    original_growth_checkout_unchanged=unchanged,optimizer_pins=snapshot['optimizer_pins'],
    regression=dict(tests=190,subtests=44,status='PASS'),
    native_cpu_replay=dict(paths=8,exact_ordinary_resumes=7,status='PASS'),
    gpu_profiles=profiles,gpu_resume=json.loads((ROOT/'outputs/gpu-resume-preflight.json').read_text(encoding='utf8'))['checks'],
    remaining_before_scientific_launch=[
      'Freeze representative selected data/mix and obtain approved full-set v2 clearance. Keep any v3/MATH audit supplementary, explicit and revision-pinned.',
      'Set the scientific sequence/batch schedule, matched seeds and lineage/continuation token accounting.',
      'Complete quality-mode growth orchestration and Team7 lazy-state/DCP compatibility; smoke gate remains enforced.',
      'Integrate and evaluate Deepjyoti routing-window implementation once available.',
      'Run matched recovery/depth/LR comparisons and finish provisional target recipes/eight-GPU feasibility tables.'],
    limitations=['Short probes only; all 52M-90M checkpoints remain engineering artifacts, not trained scientific sources.',
      'GPU stop/resume proof is an ordinary saved interruption, not a SIGKILL test.',
      'Sequence 128 and batch 4 fit; no sequence-2048 fit or steady-state rate is established.',
      'No Kaggle upload, PR modification or team message performed.'],
    approved_evaluation_contract='g9-evaluation-contract.json',
    evaluation_contract_update='G9 confirms final heldout_v1 and approved fingerprints v2. V3 merge is not a baseline prerequisite; provisional receipts remain revision-specific.')
(DEST/'readiness.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
(ROOT/'outputs/experiment-readiness.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
(DEST/'requirements-preflight.txt').write_text('numpy\nPyYAML\ntokenizers==0.23.3\npytest\n# torch: use the installed CUDA build; local checks used 2.5.1\n# pyarrow: only needed to rebuild fixtures\n',encoding='utf8')
verifier='''from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parent
manifest=json.loads((root/'source-manifest.json').read_text(encoding='utf8'))
for name,want in manifest['files'].items():
    path=root/name
    if not path.is_file() or path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest()!=want:
        raise SystemExit('Package checksum failed: '+name)
print('Verified',len(manifest['files']),'package files.')
'''
(DEST/'verify_package.py').write_text(verifier,encoding='utf8')
files={p.relative_to(DEST).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(DEST.rglob('*')) if p.is_file()}
manifest=dict(schema='g5-preflight-package/1',optimizer_pins=snapshot['optimizer_pins'],files=files)
(DEST/'source-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
out=ROOT/'outputs/g5-growth-preflight-g9-v2.zip'
with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
    for p in sorted(DEST.rglob('*')):
        if p.is_file():archive.write(p,Path('g5-growth-preflight')/p.relative_to(DEST))
receipt=dict(file=out.name,sha256=hashlib.sha256(out.read_bytes()).hexdigest(),bytes=out.stat().st_size,files=len(files)+1,
             source_directory=str(DEST),readiness=report['status'])
(ROOT/'outputs/preflight-package-receipt-g9-v2.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
print(json.dumps(receipt,indent=2))
