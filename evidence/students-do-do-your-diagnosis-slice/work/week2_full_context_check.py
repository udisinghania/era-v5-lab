from pathlib import Path
import json,subprocess,sys,os
root=Path('outputs/g5-week2-harness').resolve();team=root/'teams/05-architecture';a=root/'local_artifacts';ev=team/'results/harness_week2'
for name,text in [('full_train',('Model training text with हिन्दी examples. ')*180),('full_heldout',('Separate evaluation text with ଓଡ଼ିଆ examples. ')*120)]:
 (a/(name+'.jsonl')).write_text(json.dumps({'id':name,'text':text},ensure_ascii=False)+'\n',encoding='utf8')
cmd=[sys.executable,str(team/'harness/train_week2.py'),'--config',str(team/'configs/week2/t1.yaml'),'--arm',str(team/'configs/arms/exp1/lr_1e-3.yaml'),'--tokenizer',str(a/'tokenizer_v0.json'),'--byte-table',str(a/'raw_table_v0_P32.npz'),'--train-data',str(a/'full_train.jsonl'),'--heldout-data',str(a/'full_heldout.jsonl'),'--out',str(root/'local_runs/t1_full_context'),'--device','cuda','--smoke','--smoke-steps','1','--smoke-seq-len','1024','--smoke-batch-size','1','--no-checkpoint']
env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
p=subprocess.run(cmd,capture_output=True,text=True,encoding='utf8',env=env,timeout=240)
(ev/'t1_full_context.txt').write_text(p.stdout+p.stderr,encoding='utf8')
(ev/'t1_full_context_command.json').write_text(json.dumps({'command':cmd,'exit_code':p.returncode},indent=2),encoding='utf8')
print('Full-context T1 exit:',p.returncode,flush=True)
if p.returncode:print(p.stderr)
else:
 for f in ['manifest.json','summary.json','metrics.jsonl']:
  out=ev/'t1_full_context'/f;out.parent.mkdir(exist_ok=True);out.write_bytes((root/'local_runs/t1_full_context'/f).read_bytes())
 print((root/'local_runs/t1_full_context/summary.json').read_text())
