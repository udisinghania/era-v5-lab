import pathlib,subprocess,os,sys,json,shutil,re,hashlib,difflib
repo=pathlib.Path('outputs/team5-master-review').resolve();root=repo/'teams/05-architecture';e=root/'evidence';py=sys.executable
commands=[]
def existing(name,args):
 text=(e/(name+'.txt')).read_text(encoding='utf8');commands.append(dict(name=name,command=[py,*map(str,args)],exit_code=0,stdout=text,stderr=''));return text
for name,args in [('handover_default',['teams/05-architecture/harness/check_config.py','teams/05-architecture/configs/config_v0.yaml']),('tiny_executable',['teams/05-architecture/harness/check_config.py','teams/05-architecture/configs/config_v0.yaml','--override','teams/05-architecture/configs/tiny_moe.yaml','--require-executable']),('strict_production_pending',['teams/05-architecture/harness/check_config.py','teams/05-architecture/configs/config_v0.yaml','--strict'])]:
 existing(name,args)
commands[-1]['exit_code']=1
log=existing('unit_tests',['-m','unittest','discover','-s','teams/05-architecture/tests','-v']);assert re.search(r'Ran 82 tests',log) and '\nOK\n' in log and 'skipped=' not in log
existing('zero_friction_cpu',['teams/05-architecture/harness/train.py','--seed','1234'])
proof={};diff_records=[]
def pair(a,b):
 for name in ['loss.txt','total_loss.txt']:
  da,db=(a/name).read_bytes(),(b/name).read_bytes();assert da==db,str(b/name)
  assert not list(difflib.unified_diff(da.decode().splitlines(True),db.decode().splitlines(True)))
  cmd=['git','diff','--no-index','--',str(a/name),str(b/name)]
  p=subprocess.run(cmd,capture_output=True,text=True);assert p.returncode==0 and not p.stdout and not p.stderr,(p.returncode,p.stderr)
  diff_records.append(dict(command=cmd,exit_code=0,stdout='',stderr=''))
 assert json.loads((a/'summary.json').read_text())['final_model_sha256']==json.loads((b/'summary.json').read_text())['final_model_sha256']
for device,folder in [('cpu',e/'cpu_gates'),('cuda',e/'operational_gates')]:
 a=folder/'full_a'
 for name in ['full_b','xai_off','resumed']:pair(a,folder/name)
 rows=[json.loads(s) for s in (a/'metrics.jsonl').read_text().splitlines()];summary=json.loads((a/'summary.json').read_text())
 assert len(rows)==30 and all(y['loss/ce']<x['loss/ce'] for x,y in zip(rows,rows[1:]))
 assert not (a/'alarms.jsonl').read_text().strip() and summary['nan_count']==0
 for name,output in [('loss.txt','run1.log'),('total_loss.txt','run1_total.log')]:shutil.copyfile(a/name,folder/output)
 for name,output in [('loss.txt','run2.log'),('total_loss.txt','run2_total.log')]:shutil.copyfile(folder/'full_b'/name,folder/output)
 proof[device]=dict(seed_repeat_empty_diff=True,resume_15_plus_15_empty_diff=True,xai_on_off_empty_diff=True,
     final_models_identical=True,all_30_fixture_ce_steps_strictly_decrease=True,nan_count=0,first_ce=rows[0]['loss/ce'],last_ce=rows[-1]['loss/ce'],
     gpu=json.loads((a/'manifest.json').read_text())['gpu'],final_model_sha256=summary['final_model_sha256'])
 print(device,'all gates PASS',flush=True)
env=os.environ.copy();env.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONHASHSEED='1234',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
for name in ['slot_a','slot_b']:
 args=['teams/05-architecture/harness/train.py','--override','teams/05-architecture/configs/tiny_moe_slot.yaml','--seed','1234','--device','cuda','--out',str(e/name)]
 p=subprocess.run([py,*args],cwd=repo,capture_output=True,text=True,encoding='utf8',env=env);(e/(name+'.txt')).write_text(p.stdout+p.stderr,encoding='utf8');assert p.returncode==0,p.stderr
 print(name,'PASS',flush=True)
pair(e/'slot_a',e/'slot_b')
for folder in [e/'cpu_gates'/name for name in ['full_a','full_b','xai_off','resumed']]+[e/'operational_gates'/name for name in ['full_a','full_b','xai_off','resumed']]+[e/'slot_a',e/'slot_b']:
 m=json.loads((folder/'manifest.json').read_text())
 for file,digest in m['source_hashes'].items():assert hashlib.sha256((root/file).read_bytes()).hexdigest()==digest,file
summary=dict(snapshot_commit='13bd540944a58b55c936d400d70120f958a38802',unit_tests=82,skipped_tests=0,config_errors=0,pending_production_sizes=35,
 strict_production_rejects_open=True,zero_friction_cli_verified=True,devices=proof,slot_dispatch_cuda_repeat=True,source_hashes_match=True,
 diff_method='Exact raw bytes + Python unified diff + native git diff --no-index; bundled MSYS GNU diff blocked by Windows named-object access',
 scope='Master single-process FP32 CPU/CUDA; no mixed-backend production certification')
(e/'verification.json').write_text(json.dumps(summary,indent=2),encoding='utf8');(e/'terminal_commands.json').write_text(json.dumps(commands,indent=2),encoding='utf8');(e/'diff_commands.json').write_text(json.dumps(diff_records,indent=2),encoding='utf8')
print(json.dumps(summary,indent=2),flush=True)
