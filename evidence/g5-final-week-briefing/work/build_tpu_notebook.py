"""Self-contained TPU notebook overlay: reuses the already-uploaded G5 dataset."""
import ast
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs'
PORT=ROOT/'work/tpu-port'
REPO=ROOT/'work/growth-scientific-launcher'
embedded={p.name:p.read_text(encoding='utf8') for p in PORT.glob('*.py')}
embedded['teams/05-architecture/experiments/plan_v1.md']=(REPO/'teams/05-architecture/experiments/plan_v1.md').read_text(encoding='utf8')
for name in ['g5_adapter.py','metrics_writer.py']:
    relative='teams/08-monitoring/metrics_logger/'+name
    embedded[relative]=(REPO/relative).read_text(encoding='utf8')
hashes={name:hashlib.sha256(text.encode()).hexdigest() for name,text in embedded.items()}

def md(text):return dict(cell_type='markdown',metadata={},source=text.splitlines(keepends=True))
def code(text):
    ast.parse(text)
    return dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=text.splitlines(keepends=True))

bootstrap=(OUT/'kaggle_bootstrap.py').read_text(encoding='utf8')
install='''import importlib.util,importlib.metadata,sys,os,subprocess
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
for flag in ['XLA_USE_BF16','XLA_DOWNCAST_BF16']:
    if flag in os.environ:
        print('Removing global dtype override; using explicit BF16 autocast:',flag)
        os.environ.pop(flag)
if importlib.util.find_spec('torch_xla'):
    BACKEND='xla' # Use the matched runtime already in Kaggle's TPU image.
elif importlib.util.find_spec('torch_tpu'):
    BACKEND='native'
else:
    assert (3,11)<=sys.version_info[:2]<=(3,13), 'This paired XLA fallback needs Python 3.11–3.13.'
    already_loaded='torch' in sys.modules
    subprocess.run([sys.executable,'-m','pip','install','torch==2.8.0','--index-url','https://download.pytorch.org/whl/cpu'],check=True)
    subprocess.run([sys.executable,'-m','pip','install','torch_xla[tpu]==2.8.0'],check=True)
    if already_loaded:raise RuntimeError('Paired TPU runtime installed. Restart the kernel and rerun cells.')
    BACKEND='xla'
if BACKEND=='xla':
    os.environ['PJRT_DEVICE']='TPU'
    torch_version=importlib.metadata.version('torch')
    xla_version=importlib.metadata.version('torch_xla')
    assert torch_version.split('.')[:2]==xla_version.split('.')[:2], f'Torch/XLA versions must match: {torch_version} vs {xla_version}'
print('Backend:',BACKEND,'Python:',sys.version)
CHIPS=8
'''
setup='''import shutil,json,hashlib
BASE_ROOT=ROOT
TPU_ROOT=Path('/kaggle/working/g5-growth-tpu')
if not TPU_ROOT.exists():shutil.copytree(BASE_ROOT,TPU_ROOT)
ROOT=TPU_ROOT
FILES=__FILES__
FROZEN=ROOT/'tpu-state/frozen-v2/frozen-study.json'
for name,content in FILES.items():
    path=ROOT/name;path.parent.mkdir(parents=True,exist_ok=True)
    if FROZEN.exists() and path.exists() and path.read_text(encoding='utf8')!=content:
        raise RuntimeError('Frozen TPU code differs; keep the original notebook/code for this study: '+name)
    if not path.exists() or path.read_text(encoding='utf8')!=content:
        path.write_text(content,encoding='utf8')
os.chdir(ROOT)
os.environ['G5_HARNESS']=str(ROOT/'teams/05-architecture/harness')
def run(*args):subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,check=True)
print('Using TPU working directory:',ROOT)
'''.replace('__FILES__',repr(embedded))
tests='''# These are CPU reference checks in the target software environment.
# They do not initialize the TPU or claim hardware validation.
run('-m','unittest','test_tpu_port','-v')
if not FROZEN.exists():
    run(ROOT/'teams/05-architecture/harness/check_growth_checkpoint_readiness.py',
        '--out',ROOT/'tpu-state/checkpoint-readiness.json')
run(ROOT/'train_growth_tpu.py','prepare','--backend',BACKEND,'--chips',CHIPS)
study=json.loads(FROZEN.read_text())
assert not study['payload']['launch_blockers'],study['payload']['launch_blockers']
print('Study:',study['sha256'],'chips:',study['payload']['tpu_chips'])
print('KAS tables add 2 GiB of fixed execution data per chip. Actual memory fit is tested next.')
'''
qualification='''STAGE='dense-s1234' # Repeat with dense-s1235 after the first source.
RUN_ROOT=ROOT/'tpu-state/runs'
COMMON=['--backend',BACKEND,'--chips',CHIPS,'--manifest',FROZEN,'--stage',STAGE,'--run-root',RUN_ROOT]
# Fresh processes: 4 steps -> resume to 8; compare with an uninterrupted 8.
# This is bounded engineering evidence inside the same frozen source budget.
run(ROOT/'train_growth_tpu.py','qualify',*COMMON)
proof=json.loads((ROOT/'tpu-state/qualification'/f'{STAGE}.json').read_text())
assert proof['passed'],proof
checkpoint=json.loads((RUN_ROOT/STAGE/'latest.json').read_text())
import torch
state=torch.load(RUN_ROOT/STAGE/checkpoint['folder']/'state.pt',map_location='cpu',weights_only=False)
rows=state['history'][-4:]
rate=sum(r['tokens'] for r in rows)/sum(r['seconds'] for r in rows)
target=next(s for s in study['payload']['stages'] if s['key']==STAGE)['budget']['loss_targets']
print('Observed useful tokens/sec:',round(rate,1))
print('Rough remaining training hours (excludes future checkpoints/evaluation):',round((target-state['tokens'])/rate/3600,2))
print('Segment and memory:',(RUN_ROOT/STAGE/'last-segment.json').read_text())
del state
'''
training='''# Only run after reviewing the measured rate and memory above.
# The runner verifies the matching passing hardware recovery proof again.
run(ROOT/'train_growth_tpu.py','run',*COMMON)
print((RUN_ROOT/STAGE/'completed.json').read_text())
'''
cells=[md('''# G5 growth — Kaggle TPU v5e-8

Select **TPU v5e-8**, attach the **same existing G5 dataset**, and run cells in order.
All adapter code is embedded below: no second dataset or ZIP upload is needed.

The lab model, tokenizer, KAS head, Muon/AdamW grouping and BF16 compute are retained.
This revision corrects the prototype graph to 52.6M → 52.7M → 57.8M → 89.7M.
It reuses existing code-table caches and gives the corrected study a new frozen namespace.
Execution uses fixed KAS tables and TPU optimizer adapters tested against the native
mathematics. FP32 resident weights/gradients/momentum remain unchanged.

**Status: locally validated port; TPU operator support, 16 GB/chip memory fit,
eight-chip execution and performance are NOT yet measured.** The first hardware
step is a bounded stop/resume comparison. The long run is blocked if it fails.
'''),code(bootstrap),code(install),code(setup),code(tests),md('''The first preparation builds two immutable KAS tables on the CPU once and hashes them.
It can take a few minutes. Their total size is 2 GiB; they preserve the distinct input
and head bases from G5. Compilation on the first TPU step can also take several minutes.
Later runs reuse the code tables and per-worker compilation cache.

The study uses a global batch of 8, one document window per chip. Gradients are summed
after normalization by the global valid-token count; padding never contributes loss.
All compared arms use this same frozen TPU protocol and the two declared seeds.
'''),code(qualification),md('''Review measured throughput, estimated duration and memory before the next cell.
Passing the short comparison proves recovery for this prefix, not training quality.
The next cell resumes that SAME source to at least 100M loss targets including EOS.
Official full heldout BPB for all 15 slices runs at the frozen evaluation cadence and stage completion.
'''),code(training),md('''## Save and resume

Save the complete `/kaggle/working/g5-growth-tpu` directory before ending the session,
including `tpu-state`, generated study configs, execution tables and qualification proof.
Restore it at the **same absolute path**, with the same Torch/runtime versions and chip count.
Rerun the cells: immutable inputs are checked and the latest committed checkpoint resumes.
Kaggle working storage alone is not a durable backup. Two committed checkpoints per
active stage are retained; a completed stage keeps its final checkpoint.

Run `dense-s1235` as the second seed. Later growth stages use the same `qualify` then
`run` commands and require their trained parent to be complete. Candidate mappings are
predeclared, not promoted winners. This port uses a synchronous portable checkpoint
adapter, **not G7 DCP or the provisional G6 mixture-loader contract**.
Qualification records ordinary stopped processes; injected SIGKILL tests remain separate.
Do not compare CUDA and TPU losses as a one-change architecture experiment.
''')]
notebook=dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=5)
path=OUT/'g5-growth-kaggle-tpu.ipynb';path.write_text(json.dumps(notebook,indent=2)+'\n',encoding='utf8')
for name,text in embedded.items():
    if name.endswith('.py'):ast.parse(text)
receipt=dict(status='LOCAL_TESTS_PASS_TPU_HARDWARE_VALIDATION_PENDING',notebook=str(path),
    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),embedded_files=hashes,
    cpu_tests=6,notebook_code_syntax_checked=True,base_dataset_reupload_required=False,
    tpu_execution_tested=False,full_training_started=False)
(OUT/'tpu-notebook-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
print(json.dumps(receipt,indent=2))
