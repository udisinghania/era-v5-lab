import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import sys,copy,inspect,textwrap,json,time,statistics,gc,types
from pathlib import Path
import numpy as np
import torch
root=Path('D:/github_repos/era-v5-lab');sys.path.insert(0,str(root/'teams/05-architecture/harness'))
from week2.model import GQA
from week2.kas_v2 import KASCodec,KASHead
from week2.kas_terms import correction_row_dropout
from week2.evaluation import token_nll
out=Path(__file__).parent
report={'commit':'821c82ad','scope':'ISOLATED_LOCAL_SCREEN_NOT_END_TO_END_OR_QUALITY','gpu':torch.cuda.get_device_name(),'torch':torch.__version__}
torch.set_num_threads(1);torch.manual_seed(1234);torch.use_deterministic_algorithms(True)
def sync():torch.cuda.synchronize()
def bench(fn,repeats=8):
    for _ in range(3):fn()
    sync();rounds=[]
    for _ in range(3):
        times=[]
        for i in range(repeats):
            sync();t=time.perf_counter();fn();sync();times.append((time.perf_counter()-t)*1000)
        rounds.append(statistics.median(times))
    return {'round_median_ms':rounds,'median_ms':statistics.median(rounds)}
def compare(a,b):return {'bit_equal':torch.equal(a,b),'max_abs':(a-b).abs().max().item()}
# 1. Cache just fixed RoPE trigonometry, preserving the original calculation.
m=dict(n_embd=512,n_head=8,n_kv_head=2,n_layer=8,rope_theta=10000.0)
a=GQA(m).cuda();b=copy.deepcopy(a)
original=b.rotary
cache={}
def cached(self,x):
    key=(x.device,x.shape[-2],self.theta,self.rotary_dim)
    if key not in cache:
        inv=self.theta**(-torch.arange(0,self.rotary_dim,2,device=x.device).float()/self.rotary_dim)
        angle=torch.arange(x.shape[-2],device=x.device).float()[:,None]*inv[None,:]
        cache[key]=(angle.cos(),angle.sin())
    co,si=cache[key]
    left,right=x.float()[...,:self.rotary_dim:2],x.float()[...,1:self.rotary_dim:2]
    rotated=torch.stack((left*co-right*si,left*si+right*co),-1).flatten(-2).to(x.dtype)
    return rotated if self.rotary_dim==self.d else torch.cat((rotated,x[...,self.rotary_dim:]),dim=-1)
b.rotary=types.MethodType(cached,b)
x=torch.randn(2,1024,512,device='cuda',requires_grad=True);y=x.detach().clone().requires_grad_()
def attention(layer,inp):
    layer.zero_grad(set_to_none=True);inp.grad=None
    with torch.autocast('cuda',dtype=torch.bfloat16):z=layer(inp)
    z.float().square().mean().backward();return z.detach()
za,zb=attention(a,x),attention(b,y)
checks={'output':compare(za,zb),'input_gradient':compare(x.grad,y.grad),'parameter_gradients_bit_equal':all(torch.equal(p.grad,q.grad) for p,q in zip(a.parameters(),b.parameters()))}
base=bench(lambda:attention(a,x));new=bench(lambda:attention(b,y));report['rope_cache']={'correctness':checks,'baseline':base,'candidate':new,'before_over_after':base['median_ms']/new['median_ms'],'overlap':'G6 already documented RoPE caching in pending step-caches work'}
print('RoPE done',flush=True)
del a,b,x,y,za,zb;gc.collect();torch.cuda.empty_cache()
# 2. Evaluation dropout already returns the parameter directly without allocating/RNG.
u=torch.randn(4096,64,device='cuda');rng=torch.cuda.get_rng_state();z=correction_row_dropout(u,probability=.05,training=False)
report['evaluation_dropout']={'same_object':z is u,'same_storage':z.data_ptr()==u.data_ptr(),'rng_unchanged':torch.equal(rng,torch.cuda.get_rng_state()),'verdict':'already zero-copy; no tensor work to optimize'}
# 3. Cache only fixed codec/scales in the exact FP32 compute dtype.
with np.load(root/'teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz') as table:
    rows=table['bytes'].copy();lengths=table['lengths'].copy()
codec=KASCodec().cuda();head=KASHead(rows,lengths,512,codec).cuda().eval();candidate=copy.deepcopy(head)
# deepcopy retains a codec reference independently; fixed constants are cloned only for this experiment.
candidate._fixed_G=candidate.codec.G.float();candidate._fixed_scales=candidate.scales.float()
source=textwrap.dedent(inspect.getsource(KASHead.forward)).replace('self.codec.G.to(h.dtype)','self._fixed_G').replace('self.scales.to(h.dtype)','self._fixed_scales')
ns=dict(KASHead.forward.__globals__);exec(source,ns);candidate.forward=types.MethodType(ns['forward'],candidate)
h=torch.randn(32,512,device='cuda',requires_grad=True);j=h.detach().clone().requires_grad_();target=torch.arange(32,device='cuda')
def head_step(layer,inp):
    layer.zero_grad(set_to_none=True);inp.grad=None
    z=layer(inp);loss=token_nll(z,target).mean();loss.backward();return z.detach(),loss.detach()
z1,l1=head_step(head,h);z2,l2=head_step(candidate,j)
checks={'logits':compare(z1,z2),'loss':compare(l1,l2),'input_gradient':compare(h.grad,j.grad),'parameter_gradients_bit_equal':all(torch.equal(p.grad,q.grad) for p,q in zip(head.parameters(),candidate.parameters()))}
base=bench(lambda:head_step(head,h),5);new=bench(lambda:head_step(candidate,j),5)
report['fixed_constant_cache']={'correctness':checks,'baseline':base,'candidate':new,'before_over_after':base['median_ms']/new['median_ms'],'cache_bytes':candidate._fixed_G.numel()*4+candidate._fixed_scales.numel()*4,'warning':'prototype FP32 only; production needs dtype/device/load invalidation and shared-codec policy'}
print('KAS constants done',flush=True)
del candidate,h,j,z1,z2;head.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
# 4. Same frozen hidden states/targets, head+loss evaluation only. Full vocabulary.
hidden=torch.randn(1024,512,device='cuda');targets=torch.arange(1024,device='cuda')
@torch.no_grad()
def evaluate_head(chunk):
    return torch.cat([token_nll(head(h),t) for h,t in zip(hidden.split(chunk),targets.split(chunk))])
reference=evaluate_head(512);rows=[]
for chunk in [128,256,512,1024]:
    value=evaluate_head(chunk)
    before=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
    timing=bench(lambda:evaluate_head(chunk),3)
    extra=torch.cuda.max_memory_allocated()-before
    rows.append({'chunk':chunk,'timing':timing,'peak_extra_bytes':extra,'nll':compare(reference,value),'nll_sum_abs_diff':abs(reference.double().sum().item()-value.double().sum().item())})
    print('eval chunk',chunk,'done',flush=True)
report['eval_chunk_sweep']={'scope':'head+loss only, model.eval/no_grad, 1024 fixed synthetic hidden states, vocab131072 width512','rows':rows,'warning':'not full evaluate timing or heldout BPB; chunk GEMM shapes may change rounding'}
# Exercise the actual evaluator's byte accounting with deterministic synthetic windows.
import week2.evaluation as ev
from contextlib import nullcontext
class EvalModel(torch.nn.Module):
    def __init__(self,head):
        super().__init__();self.head=head
    def hidden(self,ids,valid):
        return hidden[ids % len(hidden)]
class Data:pass
data=Data();data.pad_id=0;data.windows=[]
for i in range(4):
    ids=list(range(i*256,(i+1)*256));targets=[(x+1)%131072 for x in ids]
    data.windows.append((ids,targets,[1]*256))
data.raw_bytes=1024;data.window_slices=[None]*4
model=EvalModel(head).cuda().eval()
integration=[]
for chunk in [128,256,512,1024]:
    ev.EVAL_HEAD_TOKENS=chunk
    value=ev.evaluate(model,data,2,torch.device('cuda'),nullcontext,max_batch_tokens=4096)
    integration.append({'chunk':chunk,'metrics':value})
report['actual_evaluate_integration']={'fixture':'synthetic deterministic hidden-state lookup plus real full-vocabulary KAS head; no transformer cost or quality claim','rows':integration}
(out/'results.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2),flush=True)
