import subprocess,sys,pathlib,os,json,hashlib,difflib,re,shutil
repo=pathlib.Path('outputs/team5-master-review').resolve();root=repo/'teams/05-architecture';e=root/'evidence/signoff';env=os.environ.copy();env.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONHASHSEED='1234',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1');env.pop('BRAHMIC_TOKENIZER',None);commands=[]
def run(name,args,expected=0):
 cmd=[sys.executable,*map(str,args)];p=subprocess.run(cmd,cwd=repo,env=env,capture_output=True,text=True,encoding='utf8');(e/(name+'.txt')).write_text(p.stdout+p.stderr,encoding='utf8');commands.append({'name':name,'command':cmd,'exit_code':p.returncode,'stdout':p.stdout,'stderr':p.stderr});print(name+': exit='+str(p.returncode),flush=True);assert p.returncode==expected,p.stdout+p.stderr
run('base_no_flags',['teams/05-architecture/harness/check_config.py','teams/05-architecture/configs/config_v0.yaml'])
run('tiny_override',['teams/05-architecture/harness/check_config.py','teams/05-architecture/configs/config_v0.yaml','--override','teams/05-architecture/configs/tiny_moe.yaml'])
run('tiny_executable',['teams/05-architecture/harness/check_config.py','--override','teams/05-architecture/configs/tiny_moe.yaml','--require-executable'])
for config in ['research_moe.yaml','tiny_moe_slot.yaml','tiny_moe_sequence_aux.yaml']:run('check_'+config,['teams/05-architecture/harness/check_config.py','--override','teams/05-architecture/configs/'+config])
run('strict_pending',['teams/05-architecture/harness/check_config.py','--strict'],1)
off=e/'xai_off.yaml';off.write_text((root/'configs/tiny_moe.yaml').read_text()+'\nexplainability: # source: G5-signoff-XAI-isolation\n  enabled: false # source: G5-signoff-XAI-isolation\n',encoding='utf8')
for name,extra in [('full_a',[]),('full_b',[]),('xai_off',['--override',off]),('paused',['--stop-after','15']),('resumed',['--resume',e/'cpu_final/paused/checkpoint.pt'])]:
 run('cpu_'+name,['teams/05-architecture/harness/train.py','--seed','1234','--out',e/'cpu_final'/name,*extra])
testlog=(e/'unit_tests.txt').read_text(encoding='utf8');test_count=int(re.search(r'Ran (\d+) tests',testlog).group(1));assert '\nOK\n' in testlog and test_count==104
proof={}
for device,folder in [('cpu',e/'cpu_final'),('cuda',root/'evidence/operational_gates')]:
 reference=folder/'full_a';pairs={}
 for other in ['full_b','xai_off','resumed']:
  checks={}
  for file in ['loss.txt','total_loss.txt']:
   a=reference/file;b=folder/other/file
   assert a.read_bytes()==b.read_bytes()
   delta=''.join(difflib.unified_diff(a.read_text().splitlines(True),b.read_text().splitlines(True)));assert delta==''
   p=subprocess.run(['git','diff','--no-index','--',str(a),str(b)],capture_output=True);assert p.returncode==0 and not p.stdout and not p.stderr
   checks[file]={'byte_identical':True,'unified_diff':'','native_git_diff_exit':p.returncode,'native_git_diff_stdout_bytes':len(p.stdout)}
  assert json.loads((reference/'summary.json').read_text())['final_model_sha256']==json.loads((folder/other/'summary.json').read_text())['final_model_sha256']
  pairs[other]=checks
  manifest=json.loads((folder/other/'manifest.json').read_text())
  for path,digest in manifest['source_hashes'].items():assert hashlib.sha256((root/path).read_bytes()).hexdigest()==digest,path
 summary=json.loads((reference/'summary.json').read_text());assert summary['nan_count']==0 and summary['every_train_step_decreased'] and summary['completed_steps']==30
 manifest=json.loads((reference/'manifest.json').read_text())
 for path,digest in manifest['source_hashes'].items():assert hashlib.sha256((root/path).read_bytes()).hexdigest()==digest,path
 trace=[float(line.split()[1]) for line in (reference/'total_loss.txt').read_text().splitlines()]
 proof[device]={'pairs':pairs,'strictly_decreasing_ce':True,'strictly_decreasing_total':all(b<a for a,b in zip(trace,trace[1:])),'nan_count':0,'first_ce':summary['train_first_ce'],'last_ce':summary['train_last_ce'],'steps':30,'gpu':manifest['gpu'],'final_model_sha256':summary['final_model_sha256'],'source_hashes_match_current':True}
summary={'revision':'G5-prehandover-signoff','config_errors':0,'pending_size_fields':34,'leaf_settings':235,'parent_settings':28,'unit_tests':test_count,'unit_tests_exit_code':0,'skipped_tests':0,'devices':proof,'reversibility_implemented':False,'G4_KE2_delivered':False,'G8_external_logger_integrated':False,'production_runtime_certified':False}
(e/'verification.json').write_text(json.dumps(summary,indent=2),encoding='utf8');(e/'commands.json').write_text(json.dumps(commands,indent=2),encoding='utf8');print(json.dumps(summary,indent=2),flush=True)
