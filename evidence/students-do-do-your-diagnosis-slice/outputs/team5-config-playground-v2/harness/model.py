"""Research prototype: Kronecker, gated GQA, latent/full-width MoE, reversible reconstruction.
Not NVIDIA Nemotron, not a reproduction of its recipe, and not G4 KE2.
"""
import array,pathlib,sys
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from input_utils import exact_byte_buffers
sys.path.insert(0,str(pathlib.Path(__file__).parent/'vendor'))
from kronecker_embeddings import KroneckerEmbedding

class RMSNorm(nn.Module):
 def __init__(self,d,eps):super().__init__();self.weight=nn.Parameter(torch.ones(d));self.eps=eps
 def forward(self,x):
  # Preserve float64 in numerical correctness tests, otherwise normalize in FP32.
  z=x if x.dtype==torch.float64 else x.float()
  return (z*torch.rsqrt(z.square().mean(-1,keepdim=True)+self.eps)).to(x.dtype)*self.weight

class Attention(nn.Module):
 def __init__(self,m):
  super().__init__();d=m['hidden_size'];self.h=m['heads'];self.kv=m['kv_heads'];self.hd=d//self.h;self.theta=m['rope_theta']
  self.q=nn.Linear(d,d,bias=False);self.k=nn.Linear(d,self.kv*self.hd,bias=False);self.v=nn.Linear(d,self.kv*self.hd,bias=False);self.out=nn.Linear(d,d,bias=False)
  self.gate=nn.Linear(d,self.h,bias=False) if m['attention_gate']=='headwise_sigmoid' else None
 def rotary(self,x):
  dtype=torch.float64 if x.dtype==torch.float64 else torch.float32
  inv=self.theta**(-torch.arange(0,self.hd,2,device=x.device,dtype=dtype)/self.hd)
  ang=torch.arange(x.shape[-2],device=x.device,dtype=dtype)[:,None]*inv[None,:]
  a,b=x[...,0::2],x[...,1::2];cs,sn=ang.cos().to(x.dtype),ang.sin().to(x.dtype)
  return torch.stack((a*cs-b*sn,a*sn+b*cs),-1).flatten(-2)
 def forward(self,x):
  b,t,d=x.shape;q=self.q(x).view(b,t,self.h,self.hd).transpose(1,2);k=self.k(x).view(b,t,self.kv,self.hd).transpose(1,2);v=self.v(x).view(b,t,self.kv,self.hd).transpose(1,2)
  q=self.rotary(q);k=self.rotary(k).repeat_interleave(self.h//self.kv,dim=1);v=v.repeat_interleave(self.h//self.kv,dim=1)
  y=F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.0)
  if self.gate is not None:y=y*self.gate(x).sigmoid().transpose(1,2).unsqueeze(-1)
  return self.out(y.transpose(1,2).contiguous().view(b,t,d))

class Expert(nn.Module):
 def __init__(self,d,f):
  super().__init__();self.gate=nn.Linear(d,f,bias=False);self.up=nn.Linear(d,f,bias=False);self.down=nn.Linear(f,d,bias=False)
 def forward(self,x):return self.down(F.silu(self.gate(x))*self.up(x))

class MoE(nn.Module):
 def __init__(self,m):
  super().__init__();d=m['hidden_size'];z=m['latent_dim'];f=m['intermediate_size'];self.k=m['top_k']
  self.router=nn.Linear(d,m['experts'],bias=False)
  self.down=nn.Linear(d,z,bias=False) if m['moe_type']=='latent' else nn.Identity()
  self.up=nn.Linear(z,d,bias=False) if m['moe_type']=='latent' else nn.Identity()
  self.experts=nn.ModuleList([Expert(z,f) for _ in range(m['experts'])]);self.shared=nn.ModuleList([Expert(d,f) for _ in range(m['shared_experts'])])
 def forward(self,x,valid):
  shape=x.shape;flat=x.reshape(-1,shape[-1]);mask=valid.reshape(-1);z=self.down(flat)
  scores=self.router(flat);scores=scores if scores.dtype==torch.float64 else scores.float()
  p=scores.softmax(-1)
  # Stable argsort makes equal-score expert choice deterministic in this slow reference.
  selected=torch.argsort(p,dim=-1,descending=True,stable=True)[:,:self.k]
  result=torch.zeros_like(z);counts=[]
  for i,e in enumerate(self.experts):
   indices=torch.where(selected.eq(i).any(-1)&mask)[0];counts.append(indices.numel())
   weighted=e(z.index_select(0,indices))*p[indices,i,None].to(z.dtype)
   # Each expert sees each selected token once; different experts can share a token.
   result=result.index_add(0,indices,weighted)
  out=self.up(result)
  for e in self.shared:out=out+e(flat)*mask[:,None]
  count=torch.tensor(counts,device=x.device,dtype=p.dtype)
  denom=mask.sum().clamp_min(1);fraction=count/(denom*self.k);mean=(p*mask[:,None]).sum(0)/denom
  aux=len(self.experts)*(fraction*mean).sum()
  return out.view(shape),aux,count

class AttentionFunction(nn.Module):
 def __init__(self,m):super().__init__();self.norm=RMSNorm(m['hidden_size'],m['norm_eps']);self.attention=Attention(m)
 def forward(self,x):return self.attention(self.norm(x))
class ExpertFunction(nn.Module):
 def __init__(self,m):super().__init__();self.norm=RMSNorm(m['hidden_size'],m['norm_eps']);self.moe=MoE(m)
 def forward(self,x,valid):return self.moe(self.norm(x),valid)
class ReversibleBlock(nn.Module):
 def __init__(self,m):super().__init__();self.f=AttentionFunction(m);self.g=ExpertFunction(m)
 def forward(self,x1,x2,valid):
  y1=x1+self.f(x2);g,a,r=self.g(y1,valid);return y1,x2+g,a,r
 def inverse(self,y1,y2,valid):
  g,_,_=self.g(y1,valid);x2=y2-g;return y1-self.f(x2),x2

class Reconstruct(torch.autograd.Function):
 """First-order custom backward, retaining final states, not each layer's states.
 Forward and inverse must be deterministic. No dropout/mixed precision is enabled.
 """
 @staticmethod
 def forward(ctx,x1,x2,valid,blocks,*parameters):
  aux=[];routes=[]
  for b in blocks:x1,x2,a,r=b(x1,x2,valid);aux.append(a);routes.append(r)
  ctx.save_for_backward(x1,x2,valid);ctx.blocks=blocks;ctx.parameters=parameters
  counts=torch.stack(routes);ctx.mark_non_differentiable(counts)
  return x1,x2,torch.stack(aux).mean(),counts
 @staticmethod
 def backward(ctx,dy1,dy2,daux,_counts):
  y1,y2,valid=ctx.saved_tensors;grads={};n=len(ctx.blocks)
  if daux is None:daux=y1.new_zeros(())
  for b in reversed(ctx.blocks):
   gp=tuple(b.g.parameters());fp=tuple(b.f.parameters())
   with torch.enable_grad():
    u=y1.detach().requires_grad_(True);g,a,_=b.g(u,valid)
    gg=torch.autograd.grad((g,a),(u,)+gp,(dy2,daux/n),allow_unused=False)
   x2=(y2-g.detach()).detach();total=dy1+gg[0]
   for p,v in zip(gp,gg[1:]):grads[id(p)]=v
   with torch.enable_grad():
    v=x2.requires_grad_(True);f=b.f(v)
    fg=torch.autograd.grad(f,(v,)+fp,total,allow_unused=False)
   x1=(y1-f.detach()).detach()
   for p,vv in zip(fp,fg[1:]):grads[id(p)]=vv
   y1,y2=x1,x2.detach();dy1,dy2=total,dy2+fg[0]
  return (dy1,dy2,None,None)+tuple(grads[id(p)] for p in ctx.parameters)

class ReversibleStack(nn.Module):
 def __init__(self,m):super().__init__();self.blocks=nn.ModuleList([ReversibleBlock(m) for _ in range(m['layers'])]);self.mode=m['reversible_backward']
 def forward(self,x,valid):
  if self.mode=='reconstruct' and torch.is_grad_enabled():
   a,b,aux,r=Reconstruct.apply(x,x,valid,self.blocks,*tuple(self.parameters()))
  else:
   a,b=x,x;auxs=[];rs=[]
   for block in self.blocks:a,b,aux,r=block(a,b,valid);auxs.append(aux);rs.append(r)
   aux=torch.stack(auxs).mean();r=torch.stack(rs)
  return (a+b)*0.5,aux,r

class Model(nn.Module):
 def __init__(self,c,tokenizer):
  super().__init__();m=c['model'];bb,ll=exact_byte_buffers(tokenizer,m['pos_dim']);lengths=array.array('h',ll)
  if sys.byteorder!='little':lengths.byteswap()
  self.embedding=KroneckerEmbedding(m['vocab_size'],m['hidden_size'],pos_dim=m['pos_dim'],mode=m['embedding_mode'],byte_buffer=torch.frombuffer(bb,dtype=torch.uint8).clone().reshape(m['vocab_size'],m['pos_dim']),length_buffer=torch.frombuffer(lengths,dtype=torch.int16).clone())
  self.stack=ReversibleStack(m) if m['residual_type']=='reversible' else StandardStack(m);self.norm=RMSNorm(m['hidden_size'],m['norm_eps']);self.head=nn.Linear(m['hidden_size'],m['vocab_size'],bias=False);self.chunk=m['logit_chunk_tokens'];self.ignore=c['data']['ignore_index']
  for name,p in self.named_parameters():
   if p.ndim==2 and name!='embedding.projection.weight':nn.init.normal_(p,std=m['init_std'])
 def chunk_loss(self,x,y):return F.cross_entropy(self.head(x).float(),y,ignore_index=self.ignore,reduction='sum')
 def forward(self,ids,labels):
  x=self.embedding(ids);x,aux,counts=self.stack(x,labels.ne(self.ignore));x=self.norm(x).reshape(-1,x.shape[-1]);y=labels.reshape(-1);loss=x.new_zeros(())
  for i in range(0,x.shape[0],self.chunk):
   xx,yy=x[i:i+self.chunk],y[i:i+self.chunk]
   loss=loss+(checkpoint(self.chunk_loss,xx,yy,use_reentrant=False,preserve_rng_state=False) if torch.is_grad_enabled() else self.chunk_loss(xx,yy))
  return loss,aux,counts

def parameter_groups(model,weight_decay):
 decay=[];no_decay=[];names={'decay':[],'no_decay':[]}
 norm_ids={id(p) for module in model.modules() if isinstance(module,RMSNorm) for p in module.parameters(recurse=False)}
 for name,p in model.named_parameters():
  exclude=id(p) in norm_ids or name.endswith('.bias');(no_decay if exclude else decay).append(p);names['no_decay' if exclude else 'decay'].append(name)
 return [dict(params=decay,weight_decay=weight_decay),dict(params=no_decay,weight_decay=0.0)],names

def lr_at(t,index):
 """Zero-based update index; warmup includes first positive rate; final update hits floor."""
 peak=t['schedule_base_learning_rate'];warm=t['warmup_steps'];decay=t['decay_steps'];steps=t['steps'];floor=t['min_lr_ratio']
 if t['schedule']=='constant':return peak
 if index<warm:return peak*(index+1)/warm
 if decay and index>=steps-decay:
  progress=(index-(steps-decay)+1)/decay;return peak*(1-(1-floor)*progress)
 return peak

class StandardStack(nn.Module):
 """Ordinary attention/MoE residuals using the same submodule names for ablations."""
 def __init__(self,m):super().__init__();self.blocks=nn.ModuleList([ReversibleBlock(m) for _ in range(m['layers'])])
 def forward(self,x,valid):
  auxs=[];routes=[]
  for b in self.blocks:
   x=x+b.f(x);y,a,r=b.g(x,valid);x=x+y;auxs.append(a);routes.append(r)
  return x,torch.stack(auxs).mean(),torch.stack(routes)
