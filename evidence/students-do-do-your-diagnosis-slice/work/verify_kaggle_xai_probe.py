import pathlib,sys,copy,json,os,tempfile,time
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
r=pathlib.Path('outputs/team5-kaggle-100m-ddp').resolve();sys.path.insert(0,str(r/'harness'))
import torch
from check_config import load_config
from model import Model
from input_utils import LocalCorpus,CorpusWindows
out=pathlib.Path('outputs/team5-kaggle-xai-1000')
for name in ['xai_on.yaml','xai_off.yaml','xai_1000_full_data.yaml']:
 c,errors=load_config(r/'configs/config_v0.yaml',out/'configs'/name);assert not errors,errors
print('All three config checks: 0 errors',flush=True)
c,errors=load_config(r/'configs/config_v0.yaml',out/'configs/xai_on.yaml')
torch.set_num_threads(1);torch.manual_seed(1234);torch.cuda.manual_seed_all(1234);torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
model=Model(c,r/'assets/tokenizer.json').cuda();off_config=copy.deepcopy(c);off_config['explainability']['enabled']=False
other=Model(off_config,r/'assets/tokenizer.json').cuda();other.load_state_dict(model.state_dict())
with tempfile.TemporaryDirectory() as temp:
 corpus=LocalCorpus(r/'assets/tokenizer.json',temp)
 try:
  corpus.load('outputs/team5-pilot-data-v0/train.jsonl.gz',2);corpus.finish();windows=CorpusWindows(corpus,[0,1],128);x,y,_=windows.batch([0],'cuda')
  cpu=torch.get_rng_state().clone();cuda=torch.cuda.get_rng_state().clone();torch.cuda.synchronize();tick=time.perf_counter()
  def run(m,enabled):
   nll,n,aux,z,lz,layers=m(x,y,enabled,enabled)
   loss=nll/n+c['moe']['aux_coefficient']*aux+c['moe']['router_z_coefficient']*z+c['output']['logit_z_coefficient']*lz
   loss.backward();return loss.detach(),layers
  a,layers=run(model,True)
  assert torch.equal(cpu,torch.get_rng_state()) and torch.equal(cuda,torch.cuda.get_rng_state()),'Probe changed RNG'
  b,_=run(other,False);assert torch.equal(a,b)
  assert all(torch.equal(p.grad,q.grad) for p,q in zip(model.parameters(),other.parameters()))
  assert all(layer.get('explain/sae') and 'explain/logit_lens_kl' in layer for layer in layers)
  torch.cuda.synchronize()
  report=dict(status='PASS',parameters=99122560,gpu=torch.cuda.get_device_name(),xai_on_off_loss_equal=True,
   all_parameter_gradients_byte_identical=True,global_cpu_and_cuda_rng_unchanged=True,sae_metrics_all_8_layers=True,
   logit_lens_kl_all_8_layers=True,seconds=time.perf_counter()-tick,optimizer_steps=0,
   scope='Actual 99.1M local CUDA forward/backward; two-rank Kaggle isolation/resume still to be run')
  (out/'local_xai_verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
 finally:corpus.close()
