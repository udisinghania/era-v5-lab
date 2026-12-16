from pathlib import Path
import json
r=Path('outputs/team5-kaggle-100m-ddp')
cells=[]
def md(s):cells.append(dict(cell_type='markdown',metadata={},source=s.splitlines(True)))
def code(s):cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=s.splitlines(True)))
md('''# 99.1M MoE: Kaggle T4 x2 DDP pilot
Attach the new **team5-kaggle-100m-ddp.zip** bundle and your existing **team5-moe-pilot-v0** data. Choose **GPU T4 x2** in notebook settings. This trains a 99,122,560-parameter model; default 200 updates are an infrastructure pilot. All computation is FP32; no DeepSpeed install is needed.

Run setup/inspection first. Set `RUN_TRAINING=True` only when ready. Start with five updates, repeat them, inspect output, then resume to update 200. See README.md for precise scope and limitations.
''')
code('''import os, sys, pathlib, shutil, zipfile, subprocess, importlib.util
from pathlib import Path
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['PYTHONHASHSEED']='1234'
os.environ['OMP_NUM_THREADS']='1'
# Install only missing light dependencies. Keep Kaggle's working CUDA/PyTorch.
for module, package in [('yaml','PyYAML'),('tokenizers','tokenizers'),('numpy','numpy')]:
    if importlib.util.find_spec(module) is None:
        subprocess.run([sys.executable,'-m','pip','install',package],check=True)
import torch
print('Python:',sys.version,'\\nTorch:',torch.__version__,'CUDA:',torch.version.cuda)
print('GPUs:',torch.cuda.device_count())
assert torch.cuda.device_count()==2, 'Select GPU T4 x2 in Kaggle notebook settings.'
for i in range(2):
    p=torch.cuda.get_device_properties(i)
    print(i,p.name,round(p.total_memory/2**30,2),'GiB')
''')
code('''ROOT=Path('/kaggle/working/team5-kaggle-100m-ddp')
if not (ROOT/'configs/kaggle_100m.yaml').exists():
    archives=list(Path('/kaggle/input').rglob('team5-kaggle-100m-ddp.zip'))
    if len(archives)==1:
        with zipfile.ZipFile(archives[0]) as z:
            base=Path('/kaggle/working').resolve()
            for item in z.infolist():
                if not (base/item.filename).resolve().is_relative_to(base):
                    raise ValueError('Unsafe archive path')
            z.extractall(base)
    else:
        configs=list(Path('/kaggle/input').rglob('kaggle_100m.yaml'))
        assert len(configs)==1, f'Attach the new bundle; found configs: {configs}'
        shutil.copytree(configs[0].parents[1],ROOT)
assert (ROOT/'harness/train_ddp.py').exists()
TOKENIZER=ROOT/'assets/tokenizer.json'
os.chdir(ROOT)
print('Code:',ROOT,'\\nTokenizer:',TOKENIZER)
''')
code('''# Automatic selection expects exactly one training and one validation source.
# If several exist, assign TRAIN and VAL explicitly using the printed file list.
def find_one(names):
    for name in names:
        found=list(Path('/kaggle/input').rglob(name))
        if len(found)==1:return found[0]
        if len(found)>1:raise ValueError(f'Choose one {name}: {found}')
    raise FileNotFoundError(f'Attach your pilot dataset; expected one of {names}')
TRAIN=find_one(['train.jsonl','train.jsonl.gz'])
VAL=find_one(['validation.jsonl','validation.jsonl.gz'])
print('Training:',TRAIN,'\\nValidation:',VAL)
assert TRAIN != VAL
''')
code('''def run_logged(command, log_path):
    log_path=Path(log_path);log_path.parent.mkdir(parents=True,exist_ok=True)
    print(' '.join(map(str,command)),flush=True)
    with log_path.open('w') as log:
        process=subprocess.Popen(list(map(str,command)),cwd=ROOT,env=os.environ.copy(),
                                 stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        try:
            for line in process.stdout:
                print(line,end='',flush=True);log.write(line);log.flush()
            result=process.wait()
        except BaseException:
            process.terminate();process.wait();raise
    if result:raise RuntimeError(f'Exit {result}; full error log: {log_path}')
    return log_path
run_logged([sys.executable,'harness/check_config.py','--override','configs/kaggle_100m.yaml'],
           '/kaggle/working/config_check.log')
run_logged([sys.executable,'harness/inspect_pilot.py','--tokenizer',TOKENIZER,
            '--data-path',TRAIN,'--validation-data-path',VAL],'/kaggle/working/input_check.log')
''')
md('''The inspector counts the real model and checks 64 documents from each source; it does not train. The default pilot also uses a deterministic 64-document slice. Keep the same configuration/code/data/world size when resuming. New output directories are required for every launch.
''')
code('''RUN_TRAINING=False  # Change to True after checking setup and input inspection.
RUNS=Path('/kaggle/working/runs')
COMMON=[sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=2',
        'harness/train_ddp.py','--device','cuda','--seed','1234','--tokenizer',str(TOKENIZER),
        '--data-path',str(TRAIN),'--validation-data-path',str(VAL)]
if RUN_TRAINING:
    run_logged(COMMON+['--out',str(RUNS/'smoke_a'),'--stop-after','5'],
               '/kaggle/working/smoke_a_console.log')
else:
    print('NOT STARTED: RUN_TRAINING is False.')
''')
code('''# Optional exact repeat: both runs use the actual 99.1M model and 2 CUDA ranks.
if RUN_TRAINING:
    run_logged(COMMON+['--out',str(RUNS/'smoke_b'),'--stop-after','5'],
               '/kaggle/working/smoke_b_console.log')
    import json
    for file in ['loss.txt','total_loss.txt']:
        assert (RUNS/'smoke_a'/file).read_bytes()==(RUNS/'smoke_b'/file).read_bytes(),f'{file}: DIFFERENT'
        print(file,': EMPTY DIFF')
    summary=json.loads((RUNS/'smoke_a/summary.json').read_text())
    print(summary)
    assert summary['parameters']==99122560 and summary['world_size']==2
    assert summary['nan_count']==0 and summary['rank_models_identical']
''')
code('''# Continue smoke_a to the scheduled 200 updates only after inspecting the smoke.
RUN_PILOT_200=False
if RUN_TRAINING and RUN_PILOT_200:
    run_logged(COMMON+['--resume',str(RUNS/'smoke_a/checkpoint.pt'),
                       '--out',str(RUNS/'pilot_200')],'/kaggle/working/pilot_200_console.log')
else:
    print('200-update pilot not started. Set both flags True when ready.')
''')
code('''# Small diagnostic archive for review; intentionally excludes GB-scale checkpoints/caches.
import zipfile
report=Path('/kaggle/working/team5_100m_ddp_results.zip')
with zipfile.ZipFile(report,'w',zipfile.ZIP_DEFLATED) as z:
    if RUNS.exists():
        for file in RUNS.rglob('*'):
            if file.is_file() and file.suffix in ['.json','.jsonl','.txt'] and 'data_cache' not in file.parts and 'validation_cache' not in file.parts:
                z.write(file,file.relative_to('/kaggle/working'))
    for log in Path('/kaggle/working').glob('*.log'):z.write(log,log.name)
print('Download diagnostic results:',report)
print('For resume, also download the desired runs/.../checkpoint.pt separately.')
''')
nb=dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
         language_info=dict(name='python')),nbformat=4,nbformat_minor=5)
(r/'KAGGLE_100M_DDP.ipynb').write_text(json.dumps(nb,indent=2),encoding='utf8')
print('Notebook written:',len(cells),'cells')
