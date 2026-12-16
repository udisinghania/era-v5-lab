from pathlib import Path
import json,hashlib,ast,zipfile,subprocess,sys
root=Path('outputs/g9-arc-kaggle-2gpu').resolve();h=root/'teams/09-evaluation/harness_code_indic'
manifest=json.loads((root/'SOURCE_CHECKOUT.json').read_text())
rel='teams/09-evaluation/harness_code_indic/run_arc_2gpu.py'
manifest['files'][rel]={'sha256':hashlib.sha256((root/rel).read_bytes()).hexdigest(),'origin':'local optional rank-safe extension; not part of upstream commit'}
manifest['execution_extension']={'entry_point':'run_arc_2gpu.py','world_size':2,'parallelism':'data parallel; one model per GPU','gpu_runtime_verified':False,'original_runner_unchanged':True}
(root/'SOURCE_CHECKOUT.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
nb=json.loads(Path('outputs/g9_arc_challenge_kaggle.ipynb').read_text())
nb['cells'][0]['source']=['# Optional two-GPU ARC repeat — not a replacement for the original result\n','Use a fresh Kaggle session AFTER your current evaluation finishes. Attach only g9-arc-kaggle-2gpu.zip as the code dataset.\n','Same pinned model, full ARC-Challenge, 25 shots, acc_norm, BF16 and batch 1 per GPU.\n','The two processes split items via lm-eval and only rank 0 writes the globally aggregated result.\n','This is a local wrapper extension: obtain G9 acceptance before using it as official rotation evidence.\n','Distributed GPU execution and speedup have not been tested here. Run the communication check first.\n']
for cell in nb['cells']:
 if cell['cell_type']!='code':continue
 s=''.join(cell['source'])
 s=s.replace("os.environ['CUDA_VISIBLE_DEVICES']='0'","os.environ['CUDA_VISIBLE_DEVICES']='0,1'")
 s=s.replace("ROOT=Path('/kaggle/working/g9-arc-kaggle')","ROOT=Path('/kaggle/working/g9-arc-kaggle-2gpu')")
 cell['source']=s.splitlines(True)
# Replace the run cell with a safe two-rank preflight and separate full-run launch.
nb['cells'][5]['source']='''# No model scoring; verifies distinct GPUs and NCCL all-reduce.
RUN_COMMUNICATION_CHECK=False
TAG='rotation_udit_qwen25_arc_challenge_2gpu'
child_env=os.environ.copy()
child_env['CUDA_VISIBLE_DEVICES']='0,1'
child_env['OMP_NUM_THREADS']='1'
child_env['MKL_NUM_THREADS']='1'
launch=[sys.executable,'-m','accelerate.commands.launch','--multi_gpu','--num_processes','2','--num_machines','1','--mixed_precision','no','--main_process_port','29571','run_arc_2gpu.py']
if RUN_COMMUNICATION_CHECK:
    subprocess.run(launch+['--tag',TAG+'_device_check','--check-only'],cwd=HARNESS,env=child_env,check=True)
else:
    print('Communication check not started; enable RUN_COMMUNICATION_CHECK first.')
'''.splitlines(True)
nb['cells'].insert(6,{'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'id':'g9-full-2gpu','source':'''RULE_198_MERGED_ON_MAIN=False
G9_ACCEPTS_TWO_GPU_EXTENSION=False
RUN_FULL_EVALUATION=False
if RULE_198_MERGED_ON_MAIN and G9_ACCEPTS_TWO_GPU_EXTENSION and RUN_FULL_EVALUATION:
    subprocess.run(launch+['--tag',TAG],cwd=HARNESS,env=child_env,check=True)
else:
    print('NOT STARTED: confirm rule/extension acceptance and enable the full run.')
'''.splitlines(True)})
# Original summary checks are reusable: same globally aggregated schema.
last=nb['cells'][-1];s=''.join(last['source'])
s=s.replace("EXPORT=Path('/kaggle/working/g9_arc_submission_artifacts')","EXPORT=Path('/kaggle/working/g9_arc_2gpu_submission_artifacts')")
s=s.replace("'harness_commit':manifest['checkout_commit']","'harness_commit':manifest['checkout_commit'],'execution':'two-GPU local extension','wrapper_sha256':r['wrapper_sha256']")
s=s.replace("for f in [RESULT,ROOT/'rotation_summary.json',ROOT/'kaggle_environment.json',ROOT/'SOURCE_CHECKOUT.json']:","for f in [RESULT,ROOT/'rotation_summary.json',ROOT/'kaggle_environment.json',ROOT/'SOURCE_CHECKOUT.json',RESULT.parent/'distributed_preflight.json']:")
s+='''
# Optional: compare with your completed single-GPU result, retaining BOTH.
SINGLE_GPU_RESULT=None  # Path to previous original results.json, if attached.
if SINGLE_GPU_RESULT:
    previous=json.loads(Path(SINGLE_GPU_RESULT).read_text())
    assert previous['revision']==r['revision']
    assert previous['n-shot']['arc_challenge']==25
    assert previous['n-samples']['arc_challenge']['effective']==1172
    previous_points=previous['results']['arc_challenge']['acc_norm,none']*100
    print('Single-GPU score:',previous_points)
    print('Two-GPU score:',score)
    print('Difference in percentage points:',score-previous_points)
    print('Do not pick whichever score is higher; report any execution differences to G9.')
'''
last['source']=s.splitlines(True)
for cell in nb['cells']:
 if cell['cell_type']=='code':ast.parse(''.join(cell['source']))
notebook=Path('outputs/g9_arc_challenge_2gpu_kaggle.ipynb');notebook.write_text(json.dumps(nb,indent=2),encoding='utf8')
readme='''# Optional two-GPU ARC evaluation repeat

Do not interrupt today's single-GPU run. This pack is for a separate fresh session.
No full benchmark, model download or distributed GPU execution was run locally.

## Contents and provenance

Original G9 files from 837769fc6642643c2085d89b7a8984d36cc3f285 are unchanged.
A separate run_arc_2gpu.py imports the official memory/attention patches and uses
lm-eval 0.4.13's HFLM/Accelerate data parallelism. One model copy per GPU; lm-eval
shards documents and gathers per-item metrics. Rank zero alone writes results.json.
No averaging of rank-local accuracies or standard errors. Full result must have
1172 effective/original examples, 25 shots, finite acc_norm and standard error.

Fixed protocol: Qwen/Qwen2.5-1.5B e5dfabbc, 4096 context, BF16, 25 shots,
batch size 1 per GPU, no chat template, no subset, no sample logs. This extension
is not the unchanged upstream run_lm_eval.py entry point: disclose the wrapper
and its hash and obtain G9 acceptance for official submission.

## Tomorrow's steps

1. Download current single-GPU results before ending its session.
2. Import g9_arc_challenge_2gpu_kaggle.ipynb into a fresh Kaggle session.
3. Attach only this code pack; enable Internet and T4 x2.
4. Run setup/dependency/source checks and pinned-weight fetch once.
5. Enable RUN_COMMUNICATION_CHECK and verify ranks on cuda:0 and cuda:1 pass.
6. Only then enable the approved full run using its separate tag.
7. Download g9_arc_2gpu_submission_artifacts.zip. Preserve the first run too.

The parent notebook may already have CUDA initialized; child_env is explicitly
0,1 for the launcher, but a fresh session avoids wasting memory on old processes.
Do not run the existing run_lm_eval.py under accelerate directly: its output
handling is not rank-safe. Do not merely remove CUDA_VISIBLE_DEVICES and assume
one process will split the benchmark. No automatic 2x speedup is promised.
CPU, tokenization and rank synchronization can limit gains. BF16 remains the
approved dtype; failures are not permission to change precision or quantize.

No official evaluation requires this repeat if the first full run is valid.
Keep both scores and investigate differences instead of choosing the better one.
Only the reviewed rotation table row goes into Git; result files/hashes go to G9 chat.

## Sources

- https://github.com/EleutherAI/lm-evaluation-harness/blob/main/README.md
- https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.13/lm_eval/evaluator.py
- https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.13/lm_eval/models/huggingface.py

## Local verification

Eight unit tests cover result scope, shot count, finite metrics, rank-zero-only
writes and overwrite protection. All pass. These test result/I/O guards only;
they do not prove GPU placement, distributed correctness, numerical equivalence
or speedup. Those require the communication check and actual two-GPU run.
'''
(root/'UPLOAD_README.md').write_text(readme,encoding='utf8')
(root/'run_command.txt').write_text('CUDA_VISIBLE_DEVICES=0,1 python -m accelerate.commands.launch --multi_gpu --num_processes 2 --num_machines 1 --mixed_precision no --main_process_port 29571 run_arc_2gpu.py --tag rotation_udit_qwen25_arc_challenge_2gpu\n',encoding='utf8')
report=subprocess.run([sys.executable,'-m','unittest','discover','-s',str(root/'tests'),'-v'],capture_output=True,text=True)
(root/'LOCAL_TEST_RESULTS.txt').write_text(report.stdout+report.stderr,encoding='utf8');assert report.returncode==0
for f in root.rglob('*.py'):ast.parse(f.read_text(encoding='utf8'))
# Verify original files are still byte-identical to the single-GPU pack.
original=json.loads(Path('outputs/g9-arc-kaggle/SOURCE_CHECKOUT.json').read_text())
assert all(hashlib.sha256((root/path).read_bytes()).hexdigest()==info['sha256'] for path,info in original['files'].items())
with zipfile.ZipFile(root.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
 for f in root.rglob('*'):
  if f.is_file() and '__pycache__' not in f.parts:z.write(f,f.relative_to(root))
print(root.with_suffix('.zip'))
print(notebook.resolve())
print('8 tests PASS; original files unchanged; all Python/notebook cells parse. GPU execution NOT tested.')
