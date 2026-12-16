from pathlib import Path
import json,ast
r=Path('outputs/team5-kaggle-xai-1000')
base=json.loads(Path('outputs/team5-kaggle-100m-ddp/KAGGLE_100M_DDP.ipynb').read_text())
cells=[]
def md(s):cells.append(dict(cell_type='markdown',metadata={},source=s.splitlines(True)))
def code(s):cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=s.splitlines(True)))
md('''# XAI, metrics, checkpoints and a fresh 1,000-step 99.1M DDP run
Use the **same code-bundle dataset and training-data dataset** as before, with **GPU T4 x2**. This notebook adds external configs and audit helpers; it does not edit the original training source/config directories, preserving earlier checkpoint provenance.

Your existing 200-step run already contains residual/attention/router diagnostics. Logit Lens and SAE were off. This notebook can enable them, verify that they do not perturb training, verify exact checkpoint resume, and launch a fresh 1,000-step schedule on the full input corpus. The random Top-K SAE is a hook/sparsity plumbing test, not a trained interpretable SAE.
''')
# Portable setup and dataset discovery from the already delivered notebook.
for i in [1,2,3]:cells.append(base['cells'][i])
code(''.join(base['cells'][4]['source']).split("run_logged([sys.executable,'harness/check_config.py'")[0])
md('''**Additive setup.** New files go to `/kaggle/working/team5_xai_1000_tools`, outside the training tree. The three configs are written before any run. Do not edit the original `harness/` or `configs/` while resuming earlier checkpoints.
''')
helper=(r/'audit_ddp.py').read_text(encoding='utf-8-sig');maker=(r/'make_configs.py').read_text(encoding='utf-8-sig')
code("EXTRAS=Path('/kaggle/working/team5_xai_1000_tools')\nEXTRAS.mkdir(exist_ok=True)\n"+
     "(EXTRAS/'audit_ddp.py').write_text("+repr(helper)+",encoding='utf8')\n"+
     "(EXTRAS/'make_configs.py').write_text("+repr(maker)+",encoding='utf8')\n"+
'''CONF=EXTRAS/'configs'
run_logged([sys.executable,EXTRAS/'make_configs.py','--root',ROOT,'--out',CONF],EXTRAS/'config_generation.log')
for name in ['xai_on.yaml','xai_off.yaml','xai_1000_full_data.yaml']:
    run_logged([sys.executable,'harness/check_config.py','--override',CONF/name],EXTRAS/(name+'.check.log'))
RUNS=Path('/kaggle/working/runs')
BASE_COMMAND=[sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=2',
              'harness/train_ddp.py','--device','cuda','--seed','1234','--tokenizer',str(TOKENIZER),
              '--data-path',str(TRAIN),'--validation-data-path',str(VAL)]
def command(config,name,stop=None,resume=None):
    result=BASE_COMMAND+['--override',str(CONF/config),'--out',str(RUNS/name)]
    if stop is not None:result+=['--stop-after',str(stop)]
    if resume is not None:result+=['--resume',str(resume)]
    return result
''')
md('''**Audit the previous run, if still present.** This reads saved records, checks formula consistency and rank data shards, and verifies that the checkpoint contains both optimizers, scheduler, curriculum, per-rank sampler/RNG state, and weights matching the final model hash. The downloaded result ZIP excludes checkpoints; this cell needs the actual local `checkpoint.pt` in Kaggle.
''')
code('''old=RUNS/'pilot_200'
if (old/'summary.json').exists():
    args=[sys.executable,EXTRAS/'audit_ddp.py',old]
    if (old/'checkpoint.pt').exists():args+=['--checkpoint']
    run_logged(args,EXTRAS/'previous_200_audit.log')
else:
    print('Previous working-directory results are absent. This does not block fresh tests.')
''')
md('''**Four short diagnostic launches.** Set RUN_DIAGNOSTICS=True. They use the real 99.1M model, two GPUs, and the same bounded data slice. The XAI-on config enables attention/residual telemetry, Logit Lens KL and the random Top-K probe at steps 1/2/4. Expected: on/off losses and final weights match; 2+2 resumed updates match four uninterrupted updates. Checkpointing is inspected with a safe CPU/memory-mapped load. No old checkpoint or old run folder is overwritten.
''')
code('''RUN_DIAGNOSTICS=False
if RUN_DIAGNOSTICS:
    jobs=[('xai_on.yaml','diag_xai_on',4,None),
          ('xai_off.yaml','diag_xai_off',4,None),
          ('xai_on.yaml','diag_paused',2,None),
          ('xai_on.yaml','diag_resumed',4,RUNS/'diag_paused/checkpoint.pt')]
    for config,name,stop,resume in jobs:
        run_logged(command(config,name,stop,resume),EXTRAS/(name+'.log'))
    for other in ['diag_xai_off','diag_resumed']:
        run_logged([sys.executable,EXTRAS/'audit_ddp.py',RUNS/'diag_xai_on','--compare',RUNS/other],
                   EXTRAS/(other+'_comparison.log'))
    run_logged([sys.executable,EXTRAS/'audit_ddp.py',RUNS/'diag_xai_on','--checkpoint'],EXTRAS/'diag_audit.log')
else:
    print('Diagnostics not started; set RUN_DIAGNOSTICS=True when ready.')
''')
md('''**Fresh 1,000-step experiment.** Set RUN_1000=True after the diagnostics pass. This starts from seed 1234, not from the 200-step checkpoint. It uses all documents in the supplied files (the scored budget is still 512,000 tokens total), 100 warmup updates, fixed context 128, native XAI taps every 50 steps, Logit Lens every 200 steps plus step 1, and the random SAE probe. Evaluation samples up to 64 fixed validation windows every 50 steps; it is not full or domain-balanced benchmark evaluation. Checkpoints save every 100 steps, keeping two numbered files plus the latest alias.

Based on your previous run, baseline training scales to roughly 22 minutes; allow additional startup, evaluation, probe and checkpoint overhead. Measure the actual time. Dataset parsing/cache construction happens separately on both ranks and can take time before the first step print.
''')
code('''RUN_1000=False
if RUN_1000:
    run_logged(command('xai_1000_full_data.yaml','xai_1000'),EXTRAS/'xai_1000_console.log')
    run_logged([sys.executable,EXTRAS/'audit_ddp.py',RUNS/'xai_1000','--checkpoint'],EXTRAS/'xai_1000_audit.log')
else:
    print('1,000-step run not started; set RUN_1000=True after diagnostic checks.')
''')
md('''If a session stops, resume the same schedule/config/data/code/world size into a NEW output directory. Use the checkpoint's actual path; do not alter the config to change training.steps. Exact reproducibility across a changed Kaggle software/hardware environment is not promised.
''')
code('''RUN_RESUME_1000=False
if RUN_RESUME_1000:
    checkpoint=RUNS/'xai_1000/checkpoint.pt'
    run_logged(command('xai_1000_full_data.yaml','xai_1000_resumed',resume=checkpoint),EXTRAS/'xai_1000_resumed.log')
    run_logged([sys.executable,EXTRAS/'audit_ddp.py',RUNS/'xai_1000_resumed','--checkpoint'],EXTRAS/'xai_1000_resumed_audit.log')
''')
code('''# Plot saved records only; this cell starts no training.
import json, math
import matplotlib.pyplot as plt
TARGET=RUNS/'xai_1000'
if (TARGET/'metrics.jsonl').exists():
    rows=[json.loads(line) for line in (TARGET/'metrics.jsonl').read_text().splitlines()]
    fig,axes=plt.subplots(2,2,figsize=(12,7))
    axes[0,0].plot([r['step'] for r in rows],[r['loss/ce'] for r in rows],alpha=.5,label='Train CE')
    val=[r for r in rows if 'val/ce_loss' in r]
    axes[0,0].plot([r['step'] for r in val],[r['val/ce_loss'] for r in val],label='Fixed holdout CE');axes[0,0].legend()
    axes[0,1].plot([r['step'] for r in val],[r['val/bpb'] for r in val]);axes[0,1].set_title('Held-out BPB')
    taps=[r for r in rows if 'explain/residual_cosine' in r['ranks'][0]['layers'][0]]
    axes[1,0].plot([r['step'] for r in taps],[sum(rank['layers'][0]['explain/residual_cosine'] for rank in r['ranks'])/len(r['ranks']) for r in taps])
    axes[1,0].set_title('Layer 0 residual cosine, rank mean')
    def global_entropy(row):
        counts=[sum(rank['layers'][0]['moe/expert_counts'][i] for rank in row['ranks']) for i in range(8)]
        total=sum(counts);p=[n/total for n in counts]
        return -sum(v*math.log(v) for v in p if v)/math.log(len(p))
    axes[1,1].plot([r['step'] for r in rows],[global_entropy(r) for r in rows]);axes[1,1].set_title('Layer 0 global expert utilization entropy')
    for ax in axes.flat:ax.set_xlabel('Optimizer update');ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(EXTRAS/'xai_1000_curves.png',dpi=150);plt.show()
else:
    print('No xai_1000 records yet.')
''')
code('''# Export diagnostics without GB-scale checkpoints or token caches.
report=Path('/kaggle/working/team5_xai_1000_results.zip')
with zipfile.ZipFile(report,'w',zipfile.ZIP_DEFLATED) as z:
    for name in ['diag_xai_on','diag_xai_off','diag_paused','diag_resumed','xai_1000','xai_1000_resumed']:
        run=RUNS/name
        if run.exists():
            for file in run.iterdir():
                if file.is_file() and file.suffix in ['.json','.jsonl','.txt']:
                    z.write(file,file.relative_to('/kaggle/working'))
    for file in EXTRAS.rglob('*'):
        if file.is_file() and file.suffix in ['.json','.yaml','.log','.png']:
            z.write(file,file.relative_to('/kaggle/working'))
print('Download:',report)
print('Download the desired checkpoint.pt separately to preserve training state.')
''')
for i,cell in enumerate(cells):
 if cell['cell_type']=='code':ast.parse(''.join(cell['source']),filename=f'cell_{i}')
nb=dict(cells=cells,metadata=base['metadata'],nbformat=4,nbformat_minor=5)
(r/'KAGGLE_XAI_CHECKPOINT_1000.ipynb').write_text(json.dumps(nb,indent=2),encoding='utf8')
print('Notebook cells:',len(cells))
