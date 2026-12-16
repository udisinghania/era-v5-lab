import ast,hashlib,json,pathlib,zipfile
out=pathlib.Path('outputs/kaggle-upload');harness=pathlib.Path('outputs/team5-moe-harness');data=pathlib.Path('outputs/team5-pilot-data-v0')
archive=out/'team5_kaggle_bundle.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
    for p in sorted(harness.rglob('*')):
        if not p.is_file():continue
        rel=p.relative_to(harness)
        include=(len(rel.parts)==1 and (p.suffix=='.py' or p.name in ['requirements.txt','README.md'])) or rel.parts[0] in ['assets','configs','vendor','tests']
        if include and '__pycache__' not in rel.parts:z.write(p,'team5_bundle/harness/'+rel.as_posix())
    for name in ['manifest.json','README.md','validation_checks.json','train.jsonl.gz','train.tokens.uint32.bin','validation.jsonl.gz','validation.tokens.uint32.bin']:
        z.write(data/name,'team5_bundle/data/'+name)
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert 'team5_bundle/harness/configs/verification_100m.yaml' in z.namelist()
    entries=len(z.namelist())
cells=[]
def md(text):cells.append(dict(cell_type='markdown',metadata={},source=text.splitlines(keepends=True)))
def code(text):
    ast.parse(text)
    cells.append(dict(cell_type='code',metadata={},source=text.splitlines(keepends=True),execution_count=None,outputs=[]))
md('''# Team 5: Kaggle T4 x2 verification

Upload the private bundle dataset, attach it using Add Input, and enable T4 x2 only when ready. This notebook does not start training unless RUN_TRAINING is explicitly set to True. Start with the tiny configuration; then repeat with the 100M configuration.

Dataset includes CC-BY-NC-4.0 Samanantar-derived records; keep the upload private and retain the supplied provenance. No credentials are required for this local upload. Existing local runs are not in this bundle.
''')
code('''from pathlib import Path
import shutil, zipfile, sys, subprocess, os

# Handles either Kaggle extracting the upload or retaining it as a ZIP.
input_root = Path('/kaggle/input')
archive_candidates = sorted(input_root.rglob('team5_kaggle_bundle.zip'))
source_candidates = [p.parent.parent for p in input_root.rglob('harness/run.py') if (p.parent.parent/'data/manifest.json').is_file()]
work_root = Path('/kaggle/working/team5_bundle')
if not (work_root/'harness/run.py').exists():
    if source_candidates:
        source_root = source_candidates[0]
        shutil.copytree(source_root/'harness', work_root/'harness')
        DATA_DIR = source_root/'data'
    elif archive_candidates:
        with zipfile.ZipFile(archive_candidates[0]) as z:
            destination = Path('/kaggle/working').resolve()
            for member in z.infolist():
                if not (destination/member.filename).resolve().is_relative_to(destination):
                    raise ValueError('Unsafe archive path')
            z.extractall(destination)
        DATA_DIR = work_root/'data'
    else:
        raise FileNotFoundError('Attach the private team5 bundle using Add Input. Expected harness/run.py and data/manifest.json or the original ZIP.')
else:
    DATA_DIR = work_root/'data' if (work_root/'data/manifest.json').exists() else source_candidates[0]/'data'
HARNESS = work_root/'harness'
TOKENIZER = HARNESS/'assets/tokenizer.json'
RUNS = Path('/kaggle/working/team5_runs')
RUNS.mkdir(exist_ok=True)
os.chdir(HARNESS)
print('Harness:', HARNESS)
print('Data:', DATA_DIR)
print('Tokenizer:', TOKENIZER)
print('Results:', RUNS)
''')
code('''# Install only missing small dependencies; do not replace Kaggle's PyTorch/CUDA build.
import importlib.util
missing = [package for module,package in [('yaml','PyYAML'),('tokenizers','tokenizers')] if importlib.util.find_spec(module) is None]
if missing:
    subprocess.run([sys.executable,'-m','pip','install',*missing],check=True)
import torch
print('Python:', sys.version)
print('PyTorch:', torch.__version__, 'CUDA runtime:', torch.version.cuda)
print('CUDA available:', torch.cuda.is_available(), 'GPU count:', torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    props=torch.cuda.get_device_properties(i)
    print(i,props.name,round(props.total_memory/2**30,2),'GiB')
assert torch.cuda.device_count() >= 2, 'Select GPU T4 x2 in notebook settings before DDP.'
''')
code('''# Dataset/tokenizer check and analytical model inspection: no training.
subprocess.run([sys.executable,'run.py','--config','configs/verification_v0.yaml','--check-inputs','--data-dir',str(DATA_DIR),'--tokenizer',str(TOKENIZER)],check=True)
subprocess.run([sys.executable,'run.py','--config','configs/verification_100m.yaml'],check=True)
''')
code('''# Correctness tests perform forward/backward but NO optimizer updates.
subprocess.run([sys.executable,'tests/test_correctness.py','--tokenizer',str(TOKENIZER)],check=True)
''')
md('''## Training cell: edit deliberately

First use tiny_ddp_a, then tiny_ddp_b with the same config. Compare the pair below. Next use model100m_ddp_a and model100m_ddp_b with configs/verification_100m.yaml. Both configs perform 20 optimizer updates. Do not change the config between the A/B pair.

A single-GPU reference uses BACKEND='plain', PROCESSES=1, and a fresh name, e.g. tiny_single_a. Compare it to tiny_ddp_a only when config/data/precision/software match. Two GPUs verify DDP; they are not a four-GPU test. DeepSpeed is a later, experimental integration step, not required for starting DDP.
''')
code('''import shlex
RUN_TRAINING = False  # Change to True only when ready to start this run.
CONFIG = 'configs/verification_v0.yaml'  # Later: configs/verification_100m.yaml
BACKEND = 'ddp'
PROCESSES = 2
RUN_NAME = 'tiny_ddp_a'  # Next identical run: tiny_ddp_b
out_dir = RUNS/RUN_NAME
if BACKEND == 'plain':
    assert PROCESSES == 1
    command = [sys.executable,'run.py']
else:
    assert BACKEND in ('ddp','deepspeed')
    command = [sys.executable,'-m','torch.distributed.run','--standalone',f'--nproc_per_node={PROCESSES}','run.py']
command += ['--train','--device','cuda','--backend',BACKEND,'--config',CONFIG,'--data-dir',str(DATA_DIR),'--tokenizer',str(TOKENIZER),'--out',str(out_dir)]
print(shlex.join(command))
if RUN_TRAINING:
    if out_dir.exists():
        raise FileExistsError('Choose a new RUN_NAME; preserve existing evidence.')
    env=os.environ.copy()
    env['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    subprocess.run(command,check=True,env=env)
else:
    print('NOT STARTED: RUN_TRAINING is False.')
''')
code('''# Compare only after both selected runs finish.
RUN_A = 'tiny_ddp_a'
RUN_B = 'tiny_ddp_b'
CROSS_SETUP = False  # True only for a controlled single-GPU/DDP numerical comparison.
if all((RUNS/name/'COMPLETED.json').exists() for name in (RUN_A,RUN_B)):
    command=[sys.executable,'compare_runs.py',str(RUNS/RUN_A),str(RUNS/RUN_B)]
    if CROSS_SETUP: command += ['--cross-setup','--atol','1e-5']
    result=subprocess.run(command,check=True,text=True,capture_output=True)
    print(result.stdout)
    comparison_path=RUNS/f'comparison_{RUN_A}_vs_{RUN_B}.txt'
    comparison_path.write_text(result.stdout,encoding='utf-8')
else:
    print('Comparison not run: complete both named runs first.')
''')
code('''# Download this results archive before ending your session.
from IPython.display import FileLink, display
if any(RUNS.iterdir()):
    result_zip=shutil.make_archive('/kaggle/working/team5_results','zip',root_dir=RUNS)
    display(FileLink(result_zip))
else:
    print('No runs/results to archive yet.')
''')
notebook=dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python',version='3')),nbformat=4,nbformat_minor=5)
(out/'Team5_Kaggle_Verification.ipynb').write_text(json.dumps(notebook,indent=2),encoding='utf-8')
summary=dict(bundle=archive.name,size_bytes=archive.stat().st_size,size_MiB=round(archive.stat().st_size/2**20,2),entries=entries,crc_check='PASS',notebook_code_cell_syntax='PASS',training_started=False)
(out/'upload_manifest.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(summary,indent=2))
