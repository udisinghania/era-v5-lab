"""Kronecker-only causal decoder with a sparse top-1 SwiGLU MoE."""
import array,math,pathlib,sys
import torch
from torch import nn
from torch.nn import functional as F
from common import exact_byte_buffers
sys.path.insert(0,str(pathlib.Path(__file__).parent/'vendor'))
from kronecker_embeddings import KroneckerEmbedding

class RMSNorm(nn.Module):
    def __init__(self,d,eps):
        super().__init__();self.weight=nn.Parameter(torch.ones(d));self.eps=eps
    def forward(self,x):
        return (x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+self.eps)).to(x.dtype)*self.weight

class Attention(nn.Module):
    def __init__(self,m):
        super().__init__();d=m['hidden_size'];self.heads=m['heads'];self.hd=d//self.heads;self.theta=m['rope_theta']
        self.qkv=nn.Linear(d,3*d,bias=False);self.output=nn.Linear(d,d,bias=False)
    def rotary(self,x):
        inv=self.theta**(-torch.arange(0,self.hd,2,device=x.device,dtype=torch.float32)/self.hd)
        angles=torch.arange(x.shape[-2],device=x.device,dtype=torch.float32)[:,None]*inv[None,:]
        a,b=x[...,0::2],x[...,1::2];cos,sin=angles.cos().to(x.dtype),angles.sin().to(x.dtype)
        return torch.stack((a*cos-b*sin,a*sin+b*cos),dim=-1).flatten(-2)
    def forward(self,x):
        B,T,D=x.shape
        q,k,v=self.qkv(x).view(B,T,3,self.heads,self.hd).unbind(2)
        q,k,v=[z.transpose(1,2) for z in (q,k,v)]
        y=F.scaled_dot_product_attention(self.rotary(q),self.rotary(k),v,is_causal=True,dropout_p=0.0)
        return self.output(y.transpose(1,2).contiguous().view(B,T,D))

class Expert(nn.Module):
    def __init__(self,d,f):
        super().__init__();self.gate=nn.Linear(d,f,bias=False);self.up=nn.Linear(d,f,bias=False);self.down=nn.Linear(f,d,bias=False)
    def forward(self,x):return self.down(F.silu(self.gate(x))*self.up(x))

class Top1MoE(nn.Module):
    def __init__(self,m):
        super().__init__();self.router=nn.Linear(m['hidden_size'],m['experts'],bias=False)
        self.experts=nn.ModuleList([Expert(m['hidden_size'],m['intermediate_size']) for _ in range(m['experts'])])
    def forward(self,x,valid):
        shape=x.shape;flat=x.reshape(-1,shape[-1]);mask=valid.reshape(-1)
        probs=self.router(flat).float().softmax(-1);choice=probs.argmax(-1);out=torch.zeros_like(flat)
        counts=[]
        for i,expert in enumerate(self.experts):
            indices=torch.where((choice==i)&mask)[0];counts.append(indices.numel())
            # Call every module, including empty-token batches. Never read an
            # expert's partitioned weights directly outside its forward method.
            expert_output=expert(flat.index_select(0,indices))
            weighted=expert_output*probs[indices,i,None].to(flat.dtype)
            out=out.index_copy(0,indices,weighted)
        count=torch.tensor(counts,device=x.device,dtype=torch.float32)
        denom=mask.sum().clamp_min(1);fractions=count/denom
        mean_prob=(probs*mask[:,None]).sum(0)/denom
        auxiliary=len(self.experts)*(fractions*mean_prob).sum()
        return out.view(shape),auxiliary,count

class Block(nn.Module):
    def __init__(self,m):
        super().__init__();self.n1=RMSNorm(m['hidden_size'],m['norm_eps']);self.n2=RMSNorm(m['hidden_size'],m['norm_eps'])
        self.attention=Attention(m);self.moe=Top1MoE(m)
    def forward(self,x,valid):
        x=x+self.attention(self.n1(x));y,aux,counts=self.moe(self.n2(x),valid)
        return x+y,aux,counts

class Model(nn.Module):
    def __init__(self,c,tokenizer_path):
        super().__init__();m=c['model'];bb,ll=exact_byte_buffers(tokenizer_path,m['pos_dim'])
        lengths=array.array('h',ll)
        if sys.byteorder!='little':lengths.byteswap()
        self.embedding=KroneckerEmbedding(vocab_size=m['vocab_size'],d_model=m['hidden_size'],pos_dim=m['pos_dim'],mode='dynamic',
            byte_buffer=torch.frombuffer(bb,dtype=torch.uint8).clone().reshape(m['vocab_size'],m['pos_dim']),
            length_buffer=torch.frombuffer(lengths,dtype=torch.int16).clone())
        self.blocks=nn.ModuleList([Block(m) for _ in range(m['layers'])]);self.norm=RMSNorm(m['hidden_size'],m['norm_eps'])
        self.head=nn.Linear(m['hidden_size'],m['vocab_size'],bias=False)
        for name,p in self.named_parameters():
            if p.ndim==2 and name!='embedding.projection.weight':nn.init.normal_(p,std=0.02)
    def forward(self,ids,labels):
        valid=labels.ne(-100);x=self.embedding(ids);aux=[];routes=[]
        for block in self.blocks:
            x,a,r=block(x,valid);aux.append(a);routes.append(r)
        logits=self.head(self.norm(x))
        ntp_sum=F.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),labels.reshape(-1),ignore_index=-100,reduction='sum')
        return ntp_sum,torch.stack(aux).mean(),torch.stack(routes)
