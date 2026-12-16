"""Update the existing Kaggle handoff with the real pool and native checkpoint fix."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs'
REPO=ROOT/'work/growth-scientific-launcher'
DEST=ROOT/'work/kaggle-ready/g5-growth'
DEST.mkdir(parents=True,exist_ok=False)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def copy_file(src,rel):
    dest=DEST/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dest)
folders=['teams/05-architecture/harness','teams/05-architecture/configs','teams/05-architecture/tests','teams/05-architecture/experiments',
         'teams/05-architecture/lab5/growth','teams/07-infrastructure/ckpt','teams/07-infrastructure/common',
         'teams/07-infrastructure/support/tests','teams/07-infrastructure/support/simulation/trainer',
         'teams/08-monitoring/metrics_logger']
for folder in folders:
    for p in (REPO/folder).rglob('*'):
        if not p.is_file() or '__pycache__' in p.parts:continue
        if p.suffix not in {'.py','.yaml','.yml','.md','.json','.txt'}:continue
        rel=p.relative_to(REPO)
        if any(s.startswith(('study-','runtime-study-')) for s in rel.parts):continue
        copy_file(p,rel)
for rel in ['teams/03-tokenizer/counts/p1536_counts.json','teams/03-tokenizer/counts/p1536_counts_by_source.json',
            'teams/04-ke2/fixtures/kas_v2/kas_v2_fixture.npz','teams/04-ke2/fixtures/kas_v2/kas_v2_fixture.json']:
    copy_file(REPO/rel,rel)
for p in (OUT/'growth-training-pool-128m').rglob('*'):
    if p.is_file():copy_file(p,Path('data/train')/p.relative_to(OUT/'growth-training-pool-128m'))
heldout=Path('D:/github_repos/era-v5-lab/teams/05-architecture/heldout_v1/data')
for name in ['heldout_v1.jsonl','heldout_v1_sources.jsonl','SHA256SUMS','heldout_manifest.json']:
    copy_file(heldout/name,Path('data/heldout')/name)
copy_file(OUT/'heldout_v1.sha256','data/heldout/heldout_v1.sha256')
copy_file(OUT/'heldout-v2-provenance.json','data/heldout/provenance.json')
copy_file(Path('C:/Users/udisi/Downloads/tokenizer_latest.json'),'artifacts/tokenizer_latest.json')
copy_file(Path('C:/Users/udisi/Documents/Codex/2026-10-24/students-do-do-your-diagnosis-slice/outputs/g5-week3-p1536/tables/raw_table_P32.npz'),'artifacts/raw_table_P32.npz')
for name in ['checkpoint-readiness-local.json','checkpoint-readiness-local.tests.txt','growth-final-regression.txt',
             'v2-clearance-reuse.json','source-ready-stop.txt','source-ready-resume.txt','controller-final-growth.txt']:
    if (OUT/name).exists():copy_file(OUT/name,Path('evidence')/name)
copy_file(REPO/'teams/09-evaluation/results/decontam_shards.md','evidence/decontam_shards.md')
plan=json.loads((OUT/'source-ready-proof-plan.json').read_text(encoding='utf8'))
plan['study_id']='g5-growth-kaggle-v1'
plan['inputs']={
    'train':'data/train/train.shard-windows.json','train_clearance':'data/train/train-v2-clearance.json',
    'heldout':'data/heldout/heldout_v1.jsonl','heldout_sources':'data/heldout/heldout_v1_sources.jsonl',
    'heldout_checksums':'data/heldout/heldout_v1.sha256','heldout_source_checksums':'data/heldout/SHA256SUMS',
    'heldout_report':'data/heldout/provenance.json','tokenizer':'artifacts/tokenizer_latest.json','byte_table':'artifacts/raw_table_P32.npz'}
plan['checkpoint_readiness']='run-state/checkpoint-readiness.json'
# Predeclare candidate continuations; the notebook runs ONLY the dense source.
dense=copy.deepcopy(plan['stages'][0]['model'])
moe=copy.deepcopy(dense);moe['moe'].update(num_experts=8,top_k=2,ffn_hidden=192)
deep=copy.deepcopy(moe);deep.update(n_layer=12,attn_pattern=['G']*12)
grown=copy.deepcopy(deep);grown['moe']['num_experts']=16
def stage(id,kind,parent,model,comparison,conversion=None):
    s=dict(id=id,kind=kind,parent=parent,model=model,tokens=100000000,comparison=comparison)
    if conversion is not None:s['conversion']=conversion
    return s
plan['stages'] += [
 stage('dense_control','continue','dense',dense,'upcycle'),
 stage('moe','upcycle','dense',moe,'upcycle',dict(seed_offset=100000,perturbation_rms=.001,router_std=.01)),
 stage('moe_control','continue','moe',moe,'depth'),
 stage('depth_terminal','depth','moe',deep,'depth',dict(layer_map=[0,1,1,2,3,3,4,5,5,6,7,7])),
 stage('depth_interior','depth','moe',deep,'depth',dict(layer_map=[0,1,2,3,4,5,6,7,0,1,2,3])),
 stage('depth_control','continue','depth_terminal',deep,'experts'),
 stage('experts','experts','depth_terminal',grown,'experts',dict(seed_offset=200000,perturbation_rms=.001))]
(DEST/'study-plan.json').write_text(json.dumps(plan,indent=2)+'\n',encoding='utf8')
patch=subprocess.check_output(['git','diff','--','teams/07-infrastructure/ckpt/ckpt.py'],cwd=REPO)
(DEST/'evidence/team7-local-checkpoint.patch').write_bytes(patch)
readme='''# G5 growth: first real dense source on Kaggle

Attach g5-growth-kaggle.zip as a private Kaggle dataset and import the notebook.
The notebook verifies the package, tests checkpoint restore on the target environment,
freezes inputs/configuration there, runs 12 source updates, then resumes the SAME source.
Choose seed 1234 first; 1235 is the second required paired seed. Only dense source runs automatically.

Prepared pool: 128,076,167 content tokens + 155,166 EOS targets; 155,166 documents.
Official full heldout_v1 (15 slices), approved v2 clearance inherited from the exact source shards.
52.63M dense model, sequence 2048, batch 2, microbatch 1; existing lab KAS model and Muon/AdamW policy.
Compute bf16; resident parameters, gradients and momentum FP32. No fp16 fallback.

GPU REQUIREMENT: native bf16, NVIDIA compute capability >=8.0. T4/P100 do not meet this
existing trainer requirement. The notebook stops explicitly on incompatible hardware.

SAVE run-state/ AND generated teams/05-architecture/configs/arms/study-g5-growth-kaggle-v1/
and configs/runtime-study-g5-growth-kaggle-v1.yaml before ending a Kaggle session.
Restore the complete g5-growth directory at the SAME absolute path and same Torch version.
Kaggle working storage alone is not a durable backup. Re-running the training cell resumes
the committed checkpoint; do not refreeze or rerun readiness into frozen evidence paths.

Every source has at least 100M scored loss targets including EOS (rounding to full batches).
The candidate graph is declared for later comparisons; no candidate is an established winner.
Local probes are engineering evidence, not a trained source or quality result.
Full heldout evaluation is retained at scheduled checkpoints and stage completion;
untrained dense initial evaluation is skipped as declared in the protocol.

Still to deliver after source training: matched recovery/depth/expert comparisons,
learning-rate-reset comparisons, per-stage kill/resume evidence, router-window integration,
and final recipes/eight-GPU feasibility for both target models. The Team7 fix is local.
No Kaggle upload, PR change or team message was performed.
'''
(DEST/'README.md').write_text(readme,encoding='utf8')
(DEST/'requirements.txt').write_text('numpy\nPyYAML\ntokenizers==0.23.3\npytest\n# Use installed CUDA Torch; pyarrow not needed for the prepared pool.\n',encoding='utf8')
verifier="""from pathlib import Path
import json,hashlib
root=Path(__file__).resolve().parent
for name,want in json.loads((root/'source-manifest.json').read_text())['files'].items():
    path=root/name
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    assert h.hexdigest()==want, 'Changed package file: '+name
print('All package checksums passed.')
"""
(DEST/'verify_package.py').write_text(verifier,encoding='utf8')
files={p.relative_to(DEST).as_posix():sha(p) for p in sorted(DEST.rglob('*')) if p.is_file()}
(DEST/'source-manifest.json').write_text(json.dumps(dict(schema='g5-kaggle-package/1',files=files),indent=2),encoding='utf8')
def md(text):return dict(cell_type='markdown',metadata={},source=text.splitlines(keepends=True))
def code(text):
    ast.parse(text)
    return dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=text.splitlines(keepends=True))
cells=[md('# G5 growth — 100M-token dense source\nAttach the private ZIP dataset. Run cells in order. Read README.md for checkpoint preservation and remaining work.'),code((OUT/'kaggle_bootstrap.py').read_text(encoding='utf8')),code('''import torch
assert torch.cuda.is_available(), 'Enable a GPU.'
assert torch.cuda.get_device_capability()[0]>=8 and torch.cuda.is_bf16_supported(), 'Native bf16 GPU required; T4/P100 are incompatible with the existing trainer.'
print(torch.__version__,torch.cuda.get_device_name(),torch.cuda.get_device_properties(0).total_memory/2**30,'GiB')
H=ROOT/'teams/05-architecture/harness'
STATE=ROOT/'run-state'; STATE.mkdir(exist_ok=True)
FROZEN=STATE/'frozen/frozen-study.json'
def run(*args):subprocess.run([sys.executable,*map(str,args)],check=True,cwd=ROOT)
if not FROZEN.exists():
    run(H/'check_growth_checkpoint_readiness.py','--out',STATE/'checkpoint-readiness.json')
    run(H/'launch_growth_study.py','freeze','--plan',ROOT/'study-plan.json','--out',FROZEN.parent)
else:
    print('Keeping the existing frozen study and its evidence unchanged.')
run(H/'launch_growth_study.py','inspect','--manifest',FROZEN)
'''),code('''SEED=1234 # Run seed 1235 as the second source later.
assert SEED in (1234,1235)
BASE=[H/'launch_growth_study.py','run','--manifest',FROZEN,'--run-root',STATE/'runs','--device','cuda','--only-stage',f'dense-s{SEED}']
# Controlled interruption: keeps the SAME 100M-token study and source.
run(*BASE,'--stop-after',12)
'''),md('Review the short-run logs and GPU memory before continuing. The next cell resumes the saved source to its frozen 100M-token budget. Save the complete working directory and checkpoint state before ending the session.'),code('''run(*BASE)
''')]
notebook=dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=5)
(OUT/'g5-growth-kaggle.ipynb').write_text(json.dumps(notebook,indent=2),encoding='utf8')
subprocess.run([__import__('sys').executable,str(DEST/'verify_package.py')],check=True)
archive=OUT/'g5-growth-kaggle.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
    for p in sorted(DEST.rglob('*')):
        if p.is_file():z.write(p,Path('g5-growth')/p.relative_to(DEST))
receipt=dict(status='PACKAGED_NOT_UPLOADED',file=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),
             files=len(files),notebook_cells_syntax_checked=True,local_checkpoint_status='PASS',
             target_environment_tests_required=True,scientific_training_started=False)
(OUT/'kaggle-package-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
print(json.dumps(receipt,indent=2))
