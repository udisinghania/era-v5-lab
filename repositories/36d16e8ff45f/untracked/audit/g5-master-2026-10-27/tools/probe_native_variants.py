import pathlib,subprocess,json,os,sys,shutil,math,hashlib
import numpy as np,yaml
r=pathlib.Path(__file__).resolve().parents[3];a=pathlib.Path(os.environ.get('G5_AUDIT_OUT', str(r/'audit/reproduced-audit')));a.mkdir(parents=True,exist_ok=True);fixtures=a/'fixtures';fixtures.mkdir(exist_ok=True)
py=sys.executable;env=os.environ.copy();env.update(PYTHONHASHSEED='1234',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',USE_LIBUV='0')
vendor=str(r/'Udit/harness/vendor');env['PYTHONPATH']=vendor
results=[]
def run(name,args,timeout=90,env_=None):
 try:
  p=subprocess.run([py,*map(str,args)],cwd=r,capture_output=True,text=True,encoding='utf8',errors='replace',timeout=timeout,env=env_ or env)
  rec=dict(name=name,command=[py,*map(str,args)],exit_code=p.returncode,stdout=p.stdout,stderr=p.stderr)
 except subprocess.TimeoutExpired as e:rec=dict(name=name,command=list(map(str,args)),exit_code='TIMEOUT',stdout=str(e.stdout),stderr=str(e.stderr))
 (a/(name+'.txt')).write_text(rec['stdout']+rec['stderr'],encoding='utf8');results.append(rec);print(name,rec['exit_code'],flush=True);return rec
for owner in ['Udit','deepjyotisaha','revantg','shivman']:
 run(owner+'_checker_default',[r/owner/'harness/check_config.py',r/owner/'configs/config_v0.yaml'])
for owner,path,flag in [('Udit','configs/tiny_moe.yaml','--override'),('shivman','configs/small/tiny_moe.yaml','--tiny')]:
 run(owner+'_checker_tiny',[r/owner/'harness/check_config.py',r/owner/'configs/config_v0.yaml',flag,r/owner/path])
run('deepjyotisaha_checker_tiny',[r/'deepjyotisaha/harness/check_config.py',r/'deepjyotisaha/configs/tiny/tiny_moe.yaml'])
run('revantg_checker_small',[r/'revantg/harness/check_config.py',r/'revantg/configs/config_small.yaml'])
# Confirm unmodified data prerequisites before any adapted probe.
run('deepjyotisaha_native_missing_data',[r/'deepjyotisaha/harness/train.py','--steps','1','--out',a/'native_deep_missing'])
run('revantg_native_missing_data',[r/'revantg/harness/train.py','--config',r/'revantg/configs/small/cpu_smoke_moe.yaml','--out',a/'native_revant_missing','--device','cpu'],30)
# Controlled fixture for Deepjyoti's native loader; original tokenizer is deliberately retained.
sys.path.insert(0,str(r/'deepjyotisaha/harness'))
from tokenizer import HFLikeTokenizer
sample=fixtures/'deep_sample';sample.mkdir(exist_ok=True)
tok=HFLikeTokenizer(r/'deepjyotisaha/assets/tokenizer_session2_enhibnte.json')
for index,source in enumerate(['english','hindi','bengali','telugu']):
 np.save(sample/(source+'_train.npy'),np.tile(np.arange(1+index,129+index,dtype=np.uint16),64))
 np.save(sample/(source+'_val.npy'),np.tile(np.arange(40+index,168+index,dtype=np.uint16),16))
np.save(sample/'token_bytes.npy',tok.token_byte_lengths());(sample/'manifest.json').write_text(json.dumps({'scope':'controlled synthetic audit fixture, not original sample','vocab_size':tok.vocab_size}))
mix={'harness_sample':{'output_dir':str(sample),'english_share':.5,'hindi_share':.25,'bengali_share':.15,'telugu_share':.1}}
(fixtures/'deep_mix.yaml').write_text(yaml.safe_dump(mix))
(fixtures/'deep_probe.yaml').write_text(yaml.safe_dump({'inherits':str(r/'deepjyotisaha/configs/tiny/tiny_moe.yaml'),'training':{'data_mix_file':str(fixtures/'deep_mix.yaml')}}))
# Controlled streams for Revant's native loader; actual Brahmic tokenizer and shape retained.
rev_data=fixtures/'revant_data';rev_data.mkdir(exist_ok=True)
rev_cfg=yaml.safe_load((r/'revantg/configs/config_v0.yaml').read_text())
for ds in rev_cfg['datasets']:
 for split in ['train','val']:np.tile(np.arange(100,356,dtype='<u4'),64).tofile(rev_data/f"{ds['name']}.{split}.bin")
(rev_data/'manifest.json').write_text(json.dumps({'scope':'controlled synthetic audit fixture, not original sample'}))
tokenizer=fixtures/'brahmic_tokenizer.json';shutil.copy2(r/'teams/05-architecture/assets/tokenizer.json',tokenizer)
for device in ['cpu','cuda']:
 for owner in ['shivman','deepjyotisaha','revantg','Udit']:
  runs=[]
  for name in ['a','b']:
   out=a/'reruns'/owner/device/name
   if owner=='shivman':args=[r/owner/'harness/train.py','--config',r/owner/'configs/config_v0.yaml','--tiny',r/owner/'configs/small/tiny_moe.yaml','--out',out,'--device',device]
   elif owner=='deepjyotisaha':args=[r/owner/'harness/train.py','--config',fixtures/'deep_probe.yaml','--steps','6','--seed','1234','--out',out,'--device',device]
   elif owner=='revantg':
    args=[r/owner/'harness/train.py','--config',r/owner/'configs/small/cpu_smoke_moe.yaml','--out',out,'--device',device]
    for setting in [f'paths.data={rev_data}',f'paths.tokenizer={tokenizer}','tokens.train_steps=6','tokens.global_batch_seqs=2','tokens.micro_batch_seqs=1','logging.eval_every=3','checkpoint.every_steps=6']:args+=['--set',setting]
   else:args=[r/owner/'harness/train.py','--tokenizer',tokenizer,'--seed','1234','--device',device,'--out',out]
   rec=run(f'{owner}_{device}_{name}',args,150);runs.append((out,rec))
   if rec['exit_code']!=0:break
  if len(runs)==2 and all(x[1]['exit_code']==0 for x in runs):
   filename='losses.txt' if owner in ['shivman','deepjyotisaha'] else 'losses.tsv' if owner=='revantg' else 'loss.txt'
   raw=[(out/filename).read_bytes() for out,_ in runs]
   report=dict(owner=owner,device=device,byte_identical=raw[0]==raw[1],trace_lines=len(raw[0].splitlines()),
      controlled_fixture=owner in ['deepjyotisaha','revantg'])
   (a/f'{owner}_{device}_comparison.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
(a/'execution_results.json').write_text(json.dumps(results,indent=2),encoding='utf8')
