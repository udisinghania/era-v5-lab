from pathlib import Path
import json,hashlib,subprocess,sys,os,time
root=Path('outputs/g5-week2-harness').resolve();team=root/'teams/05-architecture';data=Path('outputs/team5-pilot-tokenizer-v0-2026-11-01').resolve()
local=root/'local_artifacts/step3_real_data';local.mkdir(parents=True,exist_ok=True)
ev=team/'results/harness_week2/step3_real_data';ev.mkdir(parents=True,exist_ok=True)
manifest=json.loads((data/'manifest.json').read_text());selected={}
for split in ['train','validation']:
    wanted=['python','en','hi','or'];found={};first=None
    with (data/(split+'.jsonl')).open(encoding='utf8') as stream:
        for line in stream:
            r=json.loads(line)
            if first is None:first=r
            if r['language'] in wanted and r['language'] not in found and 8<=r['content_tokens']<=256:
                found[r['language']]=r
            if len(found)==len(wanted):break
    if len(found)!=len(wanted):raise ValueError('Missing bounded real-language slice: '+split)
    def subset_record(r):return {k:r[k] for k in ['id','text','language','domain','source_id','license_id','group_id','content_sha256','content_tokens']}
    records=[subset_record(found[k]) for k in wanted]
    path=local/(split+'.jsonl');path.write_text('\n'.join(json.dumps(r,ensure_ascii=False) for r in records)+'\n',encoding='utf8')
    # A real long training document for full-context allocation/backprop verification.
    full=local/('full_'+split+'.jsonl');full.write_text(json.dumps(subset_record(first),ensure_ascii=False)+'\n',encoding='utf8')
    selected[split]={'records':[{k:v for k,v in r.items() if k!='text'} for r in records],
                     'content_tokens':sum(r['content_tokens'] for r in records),'utf8_text_bytes':sum(len(r['text'].encode('utf8')) for r in records),
                     'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                     'full_context_record_id':first['id'],'full_context_record_content_tokens':first['content_tokens']}
provenance={'parent_dataset_manifest_sha256':hashlib.sha256((data/'manifest.json').read_bytes()).hexdigest(),
            'selection':'First complete source document per python/en/hi/or with 8..256 content tokens; no text edits. Full-context check uses first complete source document.',
            'selected':selected,'purpose':'Engineering integration only; NOT approved official holdout or experiment result','g9_full_check':'NOT_RUN'}
(ev/'slice_provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf8')
print('Prepared real-data slices:',{s:{k:v for k,v in info.items() if k!='records'} for s,info in selected.items()},flush=True)
env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
base=[sys.executable,str(team/'harness/train_week2.py'),'--config',str(team/'configs/week2/t1.yaml'),'--arm',str(team/'configs/arms/exp1/lr_1e-3.yaml'),'--resolution',str(team/'configs/week2/tied_ke_resolution.yaml'),'--tokenizer',str(data/'artifacts/tokenizer_v0.json'),'--byte-table',str(data/'artifacts/raw_table_v0_P32.npz'),'--seed','1234','--device','cuda','--smoke','--smoke-batch-size','1','--no-checkpoint']
commands=[]
for name,steps,seq,prefix in [('tied_real_short',2,64,''),('tied_real_full_context',1,1024,'full_')]:
    out=root/'local_runs'/name
    if out.exists():raise ValueError('Fresh run directory required: '+str(out))
    cmd=base+['--train-data',str(local/(prefix+'train.jsonl')),'--heldout-data',str(local/(prefix+'validation.jsonl')),'--out',str(out),'--smoke-steps',str(steps),'--smoke-seq-len',str(seq)]
    print('Starting',name,flush=True);start=time.perf_counter()
    p=subprocess.run(cmd,capture_output=True,text=True,encoding='utf8',env=env,timeout=300)
    (ev/(name+'.txt')).write_text(p.stdout+p.stderr,encoding='utf8')
    commands.append({'name':name,'command':cmd,'exit_code':p.returncode,'elapsed_seconds':time.perf_counter()-start})
    (ev/'commands.json').write_text(json.dumps(commands,indent=2),encoding='utf8')
    print(name,'exit',p.returncode,flush=True)
    if p.returncode:print(p.stderr,flush=True);raise SystemExit(1)
    for f in ['manifest.json','summary.json','metrics.jsonl','losses.txt','total_losses.txt']:
        dest=ev/name/f;dest.parent.mkdir(exist_ok=True);dest.write_bytes((out/f).read_bytes())
print('Both tied real-data checks completed',flush=True)
