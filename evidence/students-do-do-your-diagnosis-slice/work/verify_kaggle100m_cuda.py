import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import pathlib,sys,json,tempfile,time
r=pathlib.Path('outputs/team5-kaggle-100m-ddp').resolve();sys.path.insert(0,str(r/'harness'))
import torch
from check_config import load_config
from model import Model
from input_utils import LocalCorpus,CorpusWindows
c,errors=load_config(r/'configs/config_v0.yaml',r/'configs/kaggle_100m.yaml');assert not errors,errors
torch.set_num_threads(1);torch.manual_seed(1234);torch.cuda.manual_seed_all(1234);torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
tokenizer=r/'assets/tokenizer.json'
with tempfile.TemporaryDirectory() as temp:
 corpus=LocalCorpus(tokenizer,temp)
 try:
  corpus.load('outputs/team5-pilot-data-v0/train.jsonl.gz',2);corpus.finish()
  windows=CorpusWindows(corpus,list(range(len(corpus.docs))),128);x,y,nbytes=windows.batch([0],'cuda')
  model=Model(c,tokenizer).cuda();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();tick=time.perf_counter()
  nll,n,aux,rz,lz,_=model(x,y,False,False)
  loss=nll/n+c['moe']['aux_coefficient']*aux+c['moe']['router_z_coefficient']*rz+c['output']['logit_z_coefficient']*lz
  loss.backward();torch.cuda.synchronize()
  assert torch.isfinite(loss)
  assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
  report=dict(status='PASS',parameters=sum(p.numel() for p in model.parameters()),gpu=torch.cuda.get_device_name(),
       torch=str(torch.__version__),sequence_length=128,valid_tokens=int(n),loss=float(loss.detach()),
       forward_backward_seconds=time.perf_counter()-tick,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
       all_parameter_gradients_present_and_finite=True,optimizer_steps=0,
       scope='Actual 99.1M model, one CUDA GPU, real-data forward/backward only; no optimizer update or DDP/NCCL claim')
  (r/'evidence/full_model_cuda_forward_backward.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
 finally:corpus.close()
