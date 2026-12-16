from pathlib import Path
import shutil,json,hashlib,subprocess,ast,zipfile
root=Path('outputs/g9-arc-kaggle').resolve();src=Path('D:/github_repos/era-v5-lab');rel=Path('teams/09-evaluation/harness_code_indic');dest=root/rel
dest.mkdir(parents=True,exist_ok=True)
files=[]
for name in ['run_lm_eval.py','fetch_weights.py','published_scores.json','requirements.txt','README.md']:
 shutil.copy2(src/rel/name,dest/name);files.append(rel/name)
shutil.copytree(src/rel/'tasks',dest/'tasks',dirs_exist_ok=True)
files += [(rel/'tasks'/p.relative_to(src/rel/'tasks')) for p in (src/rel/'tasks').rglob('*') if p.is_file()]
canary=Path('teams/09-evaluation/decontam/lab_canary.py');(root/canary).parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src/canary,root/canary);files.append(canary)
commit=subprocess.check_output(['git','--git-dir='+str(src/'.git'),'rev-parse','HEAD'],text=True).strip()
manifest={'repository':'https://github.com/theschoolofai/era-v5-lab','checkout_commit':commit,'task':'arc_challenge','model':'qwen2.5-1.5b','model_revision':'e5dfabbcffd9b0c7b31d89b82c5a6b72e663f32c','shots':25,'metric':'acc_norm','published_points':54.01,'pass_tolerance_points':2.0,'rule_198_present_in_checkout':False,'files':{}}
for f in files:
 data=(root/f).read_bytes();original=subprocess.check_output(['git','--git-dir='+str(src/'.git'),'show',commit+':'+f.as_posix()])
 if f.suffix=='.py':ast.parse(data.decode('utf8'))
 manifest['files'][f.as_posix()]={'sha256':hashlib.sha256(data).hexdigest(),'matches_commit_ignoring_CRLF':data.replace(b'\r\n',b'\n')==original.replace(b'\r\n',b'\n')}
assert all(x['matches_commit_ignoring_CRLF'] for x in manifest['files'].values()),'Source differs from recorded commit'
(root/'SOURCE_CHECKOUT.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
cells=[]
def md(s):cells.append({'cell_type':'markdown','metadata':{},'source':s.splitlines(True)})
def code(s):ast.parse(s);cells.append({'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':s.splitlines(True)})
md('''# G9 rotation: Qwen2.5-1.5B / ARC-Challenge
Approved assignment: pinned e5dfabbc, 25-shot, acc_norm, full split, reference 54.01%, tolerance ±2.0 percentage points.

1. Upload g9-arc-kaggle.zip as a **private Kaggle Dataset**, attach it here.
2. Enable Internet and GPU. T4 x2 is available but this runner uses one GPU; do not use torchrun/DDP.
3. Run setup cells. Only enable the final run after confirming PR #198 is merged on main.
4. No --limit, --log-samples, chat templates, quantization or dtype substitutions.

This notebook has not been executed on Kaggle. It preserves the official scripts unchanged.
''')
code('''from pathlib import Path
import os,sys,json,hashlib,shutil,subprocess
# Must precede torch/CUDA initialization. Restart kernel if CUDA was already initialized.
os.environ['CUDA_VISIBLE_DEVICES']='0'
os.environ['G9_MODELS']='/kaggle/working/g9_models'
os.environ['HF_HOME']='/kaggle/working/hf_cache'
os.environ['PYTHONIOENCODING']='utf-8'
markers=list(Path('/kaggle/input').rglob('SOURCE_CHECKOUT.json'))
assert len(markers)==1, f'Expected one attached pack; found {markers}'
source=markers[0].parent
ROOT=Path('/kaggle/working/g9-arc-kaggle')
assert not ROOT.exists(), 'Use a fresh working folder/session; do not mix previous run outputs.'
shutil.copytree(source,ROOT)
manifest=json.loads((ROOT/'SOURCE_CHECKOUT.json').read_text())
for relative,info in manifest['files'].items():
    assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()==info['sha256'],relative
HARNESS=ROOT/'teams/09-evaluation/harness_code_indic'
print('Harness:',HARNESS)
print('Source commit:',manifest['checkout_commit'])
print('Rule file absent in packaged checkout: confirm PR #198 merge separately.')
''')
code('''# Preserve Kaggle's working CUDA PyTorch instead of replacing it blindly.
import importlib.metadata as metadata
installed_torch=metadata.version('torch')
constraints=Path('/kaggle/working/g9_torch_constraint.txt')
constraints.write_text('torch=='+installed_torch+'\\n')
requirements=[]
for line in (HARNESS/'requirements.txt').read_text().splitlines():
    line=line.strip()
    if line and not line.startswith('#') and not line.startswith('torch=='):
        requirements.append(line)
subprocess.run([sys.executable,'-m','pip','install','-c',str(constraints),*requirements],check=True)
print('Kept torch:',installed_torch)
print('If dependency resolution fails, stop and share the error; do not silently change harness versions.')
# If pip requests a restart, restart then repeat setup in a fresh session/folder.
''')
code('''import torch
assert torch.cuda.is_available(),'GPU is not enabled'
subprocess.run(['nvidia-smi'],check=True)
environment={'python':sys.version,'packages':{k:metadata.version(k) for k in ['torch','transformers','accelerate','datasets','lm_eval','huggingface_hub']},'visible_gpus':[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],'native_bf16':torch.cuda.is_bf16_supported()}
(ROOT/'kaggle_environment.json').write_text(json.dumps(environment,indent=2))
print(json.dumps(environment,indent=2))
print('Official wrapper requests bfloat16. T4 lacks native BF16; if execution fails, stop rather than switch to FP16/4-bit.')
# Import preflight only: does not load model or evaluate benchmark items.
subprocess.run([sys.executable,'run_lm_eval.py','--help'],cwd=HARNESS,check=True)
''')
code('''# Downloads only the approved pinned model; no evaluation yet.
subprocess.run([sys.executable,'-u','fetch_weights.py','--model','qwen2.5-1.5b'],cwd=HARNESS,check=True)
''')
code('''RULE_198_MERGED_ON_MAIN=False  # Set True only after checking GitHub/main or receiving G9 confirmation.
RUN_FULL_EVALUATION=False      # Set True when ready to spend GPU time on the approved full run.
TAG='rotation_udit_qwen25_arc_challenge'
if RULE_198_MERGED_ON_MAIN and RUN_FULL_EVALUATION:
    command=[sys.executable,'-u','run_lm_eval.py','--model','qwen2.5-1.5b','--tasks','arc_challenge','--num-fewshot','25','--batch-size','1','--tag',TAG]
    print(' '.join(command))
    subprocess.run(command,cwd=HARNESS,check=True)
else:
    print('NOT STARTED: confirm #198 merge and enable RUN_FULL_EVALUATION.')
''')
code('''# Inspect the official result without modifying its bytes.
from datetime import datetime
from zoneinfo import ZoneInfo
RESULT=HARNESS/'runs/qwen2.5-1.5b'/TAG/'results.json'
assert RESULT.exists(),'No completed result yet'
r=json.loads(RESULT.read_text())
assert r['revision']==manifest['model_revision']
assert r['tasks']==['arc_challenge'] and r['limit'] is None and r['samples_file'] is None
assert r['n-shot']['arc_challenge']==25
sample_counts=r['n-samples']['arc_challenge']
assert sample_counts['effective']==1172 and sample_counts['original']==1172,sample_counts
metrics=r['results']['arc_challenge']
score=metrics['acc_norm,none']*100
stderr=metrics['acc_norm_stderr,none']*100
published=54.01;delta=score-published
verdict='PASS' if abs(delta)<=2.0 else 'FAIL'
digest=hashlib.sha256(RESULT.read_bytes()).hexdigest()
summary={'model':r['hf_id'],'revision':r['revision'],'task':'arc_challenge','shots':25,'n':1172,'published_points':published,'ours_points':score,'stderr_points':stderr,'delta_points':delta,'verdict':verdict,'results_json_sha256':digest,'harness_commit':manifest['checkout_commit'],'date_IST':datetime.now(ZoneInfo('Asia/Kolkata')).date().isoformat(),'published_source':'G9 lead-approved Open LLM Leaderboard v2 anchor; include its exact source link in the final row'}
print(json.dumps(summary,indent=2))
(ROOT/'rotation_summary.json').write_text(json.dumps(summary,indent=2))
# Only summary artifacts: no samples, requests/cache databases, benchmark text or model weights.
EXPORT=Path('/kaggle/working/g9_arc_submission_artifacts');EXPORT.mkdir(exist_ok=True)
for f in [RESULT,ROOT/'rotation_summary.json',ROOT/'kaggle_environment.json',ROOT/'SOURCE_CHECKOUT.json']:
    shutil.copy2(f,EXPORT/f.name)
shutil.make_archive(str(EXPORT),'zip',EXPORT)
print('Download:',str(EXPORT)+'.zip')
print('Post results.json + SHA256 in G9 chat. Commit ONLY the reviewed rotation_checks.md row.')
''')
nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3'}},'nbformat':4,'nbformat_minor':5}
for i,c in enumerate(cells):c['id']=f'g9-arc-{i:02d}'
notebook=root.parent/'g9_arc_challenge_kaggle.ipynb';notebook.write_text(json.dumps(nb,indent=2),encoding='utf8')
(root/'UPLOAD_README.md').write_text('''# G9 ARC Kaggle code-only pack

Source: lab checkout 837769fc6642643c2085d89b7a8984d36cc3f285 (3 Nov).
Official source files are unchanged; source hashes and Git-byte comparisons are recorded.
Upload this ZIP as a private Kaggle Dataset and attach it to g9_arc_challenge_kaggle.ipynb.
The notebook is supplied separately. No model weights or benchmark data are bundled.
The pinned weights and dataset are downloaded in Kaggle with Internet enabled.

Prerequisite: #198 is not in this checkout; confirm its merge before enabling evaluation.
One GPU, no DDP. The wrapper's nvidia-smi metadata helper may report an error when
multiple physical GPUs are returned; the notebook separately records GPU information.
This does not justify modifying scoring or silently changing precision.
Keep working Kaggle PyTorch; pinned non-torch requirements may fail if incompatible.
No Kaggle execution, GPU success, model download or score reproduction has been tested here.

After running: post results.json + SHA256 in G9 chat. Commit only the reviewed
results/rotation_checks.md row, not this pack, weights, caches, raw outputs or notebook.
''',encoding='utf8')
with zipfile.ZipFile(root.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
 for f in root.rglob('*'):
  if f.is_file() and '__pycache__' not in f.parts:z.write(f,f.relative_to(root))
print('Bundle:',root.with_suffix('.zip'))
print('Notebook:',notebook)
print('Copied source files:',len(files),'All match Git commit ignoring CRLF; notebook code cells parse.')
