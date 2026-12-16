import pathlib,subprocess,os,sys,json,shutil,re,hashlib,time
repo=pathlib.Path('outputs/team5-master-review').resolve();root=repo/'teams/05-architecture';e=root/'evidence';py=sys.executable
env=os.environ.copy();env.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONHASHSEED='1234',BRAHMIC_TOKENIZER=str(root/'assets/tokenizer.json'),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
commands=[]
def run(name,args,expected=0,timeout=600):
 cmd=[py,*map(str,args)];p=subprocess.run(cmd,cwd=repo,capture_output=True,text=True,encoding='utf8',errors='replace',env=env,timeout=timeout)
 text=p.stdout+p.stderr;(e/(name+'.txt')).write_text(text,encoding='utf8');commands.append(dict(name=name,command=cmd,exit_code=p.returncode,stdout=p.stdout,stderr=p.stderr))
 print(name,':',p.returncode,flush=True)
 if p.returncode!=expected:raise RuntimeError(name+'\n'+text[-9000:])
 return text
run('handover_default',['teams/05-architecture/harness/check_config.py','teams/05-architecture/configs/config_v0.yaml'])
run('tiny_executable',['teams/05-architecture/harness/check_config.py','teams/05-architecture/configs/config_v0.yaml','--override','teams/05-architecture/configs/tiny_moe.yaml','--require-executable'])
run('strict_production_pending',['teams/05-architecture/harness/check_config.py','teams/05-architecture/configs/config_v0.yaml','--strict'],1)
for name in ['research_moe.yaml','tiny_moe_slot.yaml','tiny_moe_sequence_aux.yaml']:
 run('check_'+name,['teams/05-architecture/harness/check_config.py','--override','teams/05-architecture/configs/'+name])
log=run('unit_tests',['-m','unittest','discover','-s','teams/05-architecture/tests','-v'])
count=int(re.search(r'Ran (\d+) tests',log).group(1));assert 'skipped=' not in log and '\nskipped ' not in log
cpu=e/'cpu_gates';cpu.mkdir(exist_ok=True)
# Actual zero-friction CLI, no tokenizer/config/output flags.
run('zero_friction_cpu',['teams/05-architecture/harness/train.py','--seed','1234'])
a=sorted((root/'runs').glob('seed1234_run*'))[-1]
for name,extra in [('full_b',[]),('xai_off',['--override',str(e/'xai_off.yaml')]),('paused',['--stop-after','15']),('resumed',['--resume',str(cpu/'paused/checkpoint.pt')])]:
 if name=='xai_off':(e/'xai_off.yaml').write_text((root/'configs/tiny_moe.yaml').read_text()+'\nexplainability:\n  enabled: false # source: master zero-perturbation gate\n')
 run('cpu_'+name,['teams/05-architecture/harness/train.py','--seed','1234','--device','cpu','--out',cpu/name,*extra])
full_a=cpu/'full_a';full_a.mkdir()
for filename in ['loss.txt','total_loss.txt','loss_hex.txt','manifest.json','metrics.jsonl','summary.json','alarms.jsonl']:shutil.copyfile(a/filename,full_a/filename)
proof={}
def check_pair(reference,other):
 for file in ['loss.txt','total_loss.txt']:
  assert (reference/file).read_bytes()==(other/file).read_bytes(),str(other/file)
  diff=subprocess.run([r'C:\Program Files\Git\usr\bin\diff.exe','-u',str(reference/file),str(other/file)],capture_output=True,text=True)
  assert diff.returncode==0 and diff.stdout=='' and diff.stderr==''
 assert json.loads((reference/'summary.json').read_text())['final_model_sha256']==json.loads((other/'summary.json').read_text())['final_model_sha256']
for device,folder,ref in [('cpu',cpu,cpu/'full_a'),('cuda',e/'operational_gates',e/'operational_gates/full_a')]:
 for name in ['full_b','xai_off','resumed']:check_pair(ref,folder/name)
 summary=json.loads((ref/'summary.json').read_text());rows=[json.loads(line) for line in (ref/'metrics.jsonl').read_text().splitlines()]
 assert len(rows)==30 and all(b['loss/ce']<a['loss/ce'] for a,b in zip(rows,rows[1:]))
 assert summary['nan_count']==0 and not (ref/'alarms.jsonl').read_text().strip()
 for file in ['loss.txt','total_loss.txt']:shutil.copyfile(ref/file,folder/('run1.log' if file=='loss.txt' else 'run1_total.log'));shutil.copyfile(folder/'full_b'/file,folder/('run2.log' if file=='loss.txt' else 'run2_total.log'))
 proof[device]=dict(seed_repeat_empty_diff=True,resume_15_plus_15_empty_diff=True,xai_on_off_empty_diff=True,
     final_models_identical=True,all_30_fixture_ce_steps_strictly_decrease=True,nan_count=0,first_ce=rows[0]['loss/ce'],last_ce=rows[-1]['loss/ce'],
     gpu= json.loads((ref/'manifest.json').read_text())['gpu'],final_model_sha256=summary['final_model_sha256'])
# Alternate dispatch gets a new actual training repeat, not just one-forward closeness.
for name in ['slot_a','slot_b']:
 run(name,['teams/05-architecture/harness/train.py','--override','teams/05-architecture/configs/tiny_moe_slot.yaml','--seed','1234','--device','cuda','--out',e/name])
check_pair(e/'slot_a',e/'slot_b')
# True source/provenance equality for executed main gates.
for folder in [cpu/'full_a',cpu/'full_b',cpu/'xai_off',cpu/'resumed',e/'operational_gates/full_a',e/'operational_gates/full_b',e/'operational_gates/xai_off',e/'operational_gates/resumed']:
 manifest=json.loads((folder/'manifest.json').read_text())
 for file,digest in manifest['source_hashes'].items():assert hashlib.sha256((root/file).read_bytes()).hexdigest()==digest,file
summary=dict(snapshot_commit='13bd540944a58b55c936d400d70120f958a38802',unit_tests=count,skipped_tests=0,config_errors=0,pending_production_sizes=35,
 strict_production_rejects_open=True,zero_friction_cli_verified=True,devices=proof,slot_dispatch_cuda_repeat=True,source_hashes_match=True,
 scope='Master single-process FP32 CPU/CUDA; no mixed-backend production certification')
(e/'verification.json').write_text(json.dumps(summary,indent=2),encoding='utf8');(e/'terminal_commands.json').write_text(json.dumps(commands,indent=2),encoding='utf8')
print(json.dumps(summary,indent=2),flush=True)
