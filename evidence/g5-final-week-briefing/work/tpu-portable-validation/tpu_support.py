"""TPU execution adapters for the existing G5 model and optimizer mathematics.

No model parameters are added. Canonical KAS constants remain CPU float64;
their fixed execution tables use float32. Checkpoint state stays portable.
"""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import types

import numpy as np
import torch
from torch.nn import functional as F

from week2.kas_terms import correction_row_dropout
from week2.optim import Muon, Optimizers, zeropower_batched, lr_scale
from week2.growth_reference import _schema
from week2.growth_optimizer import validate_parameter_state


def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(1048576),b''):h.update(part)
    return h.hexdigest()


def cpu_tree(obj):
    if isinstance(obj,torch.Tensor):return obj.detach().cpu().clone()
    if isinstance(obj,dict):return {k:cpu_tree(v) for k,v in obj.items()}
    if isinstance(obj,list):return [cpu_tree(v) for v in obj]
    if isinstance(obj,tuple):return tuple(cpu_tree(v) for v in obj)
    return copy.deepcopy(obj)


def atomic_save(obj,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    name=None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
            name=Path(f.name);torch.save(obj,f);f.flush();os.fsync(f.fileno())
        name.replace(path)
    finally:
        if name is not None:name.unlink(missing_ok=True)


def build_codes(rows,lengths,codec,directory):
    """Build each immutable table once, with bounded CPU workspace and hashes."""
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    identity=dict(rows=hashlib.sha256(np.asarray(rows).tobytes()).hexdigest(),
                  lengths=hashlib.sha256(np.asarray(lengths).tobytes()).hexdigest(),
                  G=file_tensor_sha(codec.G),Phi=file_tensor_sha(codec.Phi),implementation=file_sha(__file__))
    receipt=directory/'codes.json'
    if receipt.exists():
        report=json.loads(receipt.read_text())
        if report['identity']!=identity:raise ValueError('KAS code-table inputs changed')
        for name,want in report['files'].items():
            if file_sha(directory/name)!=want:raise ValueError('KAS code table changed: '+name)
        return report
    paths=[directory/'input.npy',directory/'head.npy']
    output=[np.lib.format.open_memmap(str(p)+'.partial',mode='w+',dtype=np.float32,shape=(len(rows),2048)) for p in paths]
    G=codec.G.cpu().numpy();Phi=codec.Phi.cpu().numpy()
    for start in range(0,len(rows),512):
        r=np.asarray(rows[start:start+512]);lens=np.asarray(lengths[start:start+512])
        mask=np.arange(r.shape[1])[None,:]<lens[:,None]
        values=np.where(mask[:,:,None],G[r]/np.sqrt(lens)[:,None,None],0)
        positions=np.zeros((len(r),64,32),dtype=np.float64)
        positions[:,:,:r.shape[1]]=values.transpose(0,2,1)
        output[0][start:start+len(r)]=(positions@Phi).reshape(len(r),2048).astype(np.float32)
        # The lab head uses the unrotated position basis; Phi belongs to input.
        head=np.zeros((len(r),64,32),dtype=np.float32)
        head[:,:,:r.shape[1]]=(G.astype(np.float32)[r]*mask[:,:,None]
            *np.asarray(lens,dtype=np.float64).__pow__(-.5).astype(np.float32)[:,None,None]).transpose(0,2,1)
        output[1][start:start+len(r)]=head.reshape(len(r),2048)
    for array in output:
        array.flush();array._mmap.close()
    del output
    for p in paths:Path(str(p)+'.partial').replace(p)
    report=dict(identity=identity,files={p.name:file_sha(p) for p in paths})
    receipt.write_text(json.dumps(report,indent=2)+'\n')
    return report


def file_tensor_sha(value):
    from week2.growth_reference import tensor_sha256
    return tensor_sha256(value)


def input_forward(self,ids):
    with torch.autocast(device_type=ids.device.type,enabled=False):
        return F.linear(F.embedding(ids,self._tpu_codes),self.projection.weight.float())


def head_forward(self,hidden):
    shape=hidden.shape[:-1]
    with torch.autocast(device_type=hidden.device.type,enabled=False):
        h=hidden.reshape(-1,self.in_features).float()
        scores=(h@self.W_out.float())@self._tpu_codes.t()
        correction=correction_row_dropout(self.tok_u,probability=self.tok_dropout,training=self.training)
        logits=scores*self.beta[self.lengths]+self.unigram+(h@self.tok_c.t())@correction.t()
    return logits.reshape(*shape,self.out_features)


def attach_tables(model,input_codes,head_codes,device):
    """Preserve state keys and canonical CPU doubles; move only execution views."""
    if model.spec.get('head_mode')!='kas_v2':raise ValueError('TPU adapter requires the pinned KAS V2 model')
    canonical=dict(model.codec._buffers)
    model.codec._buffers.clear()
    try:model.to(device)
    finally:model.codec._buffers.update(canonical)
    for module,codes,forward in [(model.embedding,input_codes,input_forward),(model.head,head_codes,head_forward)]:
        if tuple(codes.shape)!=(model.spec['vocab_size'],2048):raise ValueError('Wrong KAS execution-table shape')
        object.__setattr__(module,'_tpu_codes',codes.to(device=device,dtype=torch.float32))
        module.forward=types.MethodType(forward,module)
    return model


def static_loss(model,x,y):
    """Fixed projection shape. Ignored positions contribute zero NLL."""
    return F.cross_entropy(model(x,y!=-100).float().reshape(-1,model.spec['vocab_size']),
                           y.reshape(-1),ignore_index=-100,reduction='sum')


def pad_batch(x,y,size,pad_id):
    if x.shape[1]>size:raise ValueError('Batch exceeds frozen length')
    return F.pad(x,(0,size-x.shape[1]),value=pad_id),F.pad(y,(0,size-y.shape[1]),value=-100)


class StaticMuon(Muon):
    """Same NS/momentum update, with device masks instead of host zero tests.

    Internal buffers are preallocated for graph stability. Canonical export
    omits never-active buffers, preserving lazy-state checkpoint semantics.
    """
    def __init__(self,params,**kwargs):
        super().__init__(params,**kwargs);self.used={};self.rate=None
        self._allocate()

    def _allocate(self):
        for group in self.param_groups:
            for p in group['params']:
                populated='buf' in self.state.get(p,{})
                self.state[p].setdefault('buf',torch.zeros_like(p))
                self.used[p]=torch.tensor(populated,device=p.device)

    @torch.no_grad()
    def step(self,closure=None):
        for group in self.param_groups:
            shapes={}
            for p in group['params']:
                if p.grad is not None:shapes.setdefault(tuple(p.shape),[]).append(p)
            for shape,ps in shapes.items():
                grad=torch.stack([p.grad for p in ps]);old=torch.stack([self.state[p]['buf'] for p in ps])
                active=(grad!=0).flatten(1).any(1)
                momentum=torch.where(active[:,None,None],torch.lerp(old,grad,1-group['momentum']),old)
                g=torch.lerp(grad,momentum,group['momentum']) if group['nesterov'] else momentum
                update=zeropower_batched(g,group['ns_steps']).to(grad.dtype)
                rate=self.rate if self.rate is not None else group['lr']
                for i,p in enumerate(ps):
                    self.state[p]['buf'].copy_(momentum[i])
                    self.used[p].logical_or_(active[i])
                    candidate=p-update[i]*(rate*max(1.0,shape[0]/shape[1])**.5)
                    p.copy_(torch.where(active[i],candidate,p))

    def state_dict(self):
        state=super().state_dict()
        flags=torch.stack([self.used[p] for g in self.param_groups for p in g['params']]).cpu().tolist()
        ids=[i for g in state['param_groups'] for i in g['params']]
        state['state']={i:s for i,s in state['state'].items() if flags[ids.index(i)]}
        return state

    def load_state_dict(self,state):
        super().load_state_dict(state);self.used={};self._allocate()


class StaticAdamW(torch.optim.AdamW):
    """AdamW with device-side bias correction; only the small 0D/1D group."""
    @torch.no_grad()
    def step(self,closure=None):
        for group in self.param_groups:
            if group.get('amsgrad') or group.get('maximize'):raise ValueError('Unsupported AdamW variant')
            b1,b2=group['betas'];rate=self.rate if self.rate is not None else group['lr']
            for p in group['params']:
                if p.grad is None:continue
                state=self.state[p]
                if not state:
                    state.update(step=torch.zeros((),device=p.device),exp_avg=torch.zeros_like(p),exp_avg_sq=torch.zeros_like(p))
                state['step'].add_(1)
                p.mul_(1-rate*group['weight_decay'])
                state['exp_avg'].lerp_(p.grad,1-b1)
                state['exp_avg_sq'].mul_(b2).addcmul_(p.grad,p.grad,value=1-b2)
                correction1=1-torch.pow(b1,state['step']);correction2=1-torch.pow(b2,state['step'])
                denominator=state['exp_avg_sq'].sqrt()/correction2.sqrt()+group['eps']
                p.add_(-(rate/correction1)*state['exp_avg']/denominator)

    def load_state_dict(self,state):
        super().load_state_dict(state)
        for p,s in self.state.items():
            if 'step' in s:s['step']=s['step'].to(p.device)


class TpuOptimizer(Optimizers):
    def __init__(self,model,settings,total_steps,completed=0):
        from week2.optim import MUON
        if settings['name']!='muon' or settings.get('head_sgd'):raise ValueError('TSAI hybrid optimizer required')
        named=list(model.named_parameters())
        if any(p.ndim>2 or not p.requires_grad for _,p in named):raise ValueError('Unexpected/frozen parameter')
        muon=StaticMuon([p for _,p in named if p.ndim==2],lr=settings['muon_lr'],weight_decay=0.,**MUON)
        adam=StaticAdamW([p for _,p in named if p.ndim<2],lr=settings['lr'],betas=tuple(settings['betas']),
                         eps=settings['eps'],weight_decay=settings['weight_decay'])
        adam.rate=None
        super().__init__([('muon',muon),('adamw',adam)])
        self.settings=settings;self.total_steps=total_steps
        device=next(model.parameters()).device
        self.counter=torch.tensor(float(completed),device=device)
        for kind,inner in self.named:
            for group in inner.param_groups:group['base_lr']=settings['muon_lr' if kind=='muon' else 'lr']

    def step(self):
        self.counter.add_(1)
        o=self.settings;scale=torch.ones_like(self.counter)
        if o.get('schedule')=='wsd':
            warm=round(o['warmup_frac']*self.total_steps);decay=round(o['decay_frac']*self.total_steps)
            if warm:scale=torch.where(self.counter<=warm,self.counter/warm,scale)
            if decay:
                tail=1-(1-o['final_lr_frac'])*(self.counter-(self.total_steps-decay))/decay
                scale=torch.where(self.counter>self.total_steps-decay,tail,scale)
        elif o.get('schedule','constant')!='constant':raise ValueError('Unknown schedule')
        for kind,inner in self.named:
            inner.rate=scale*o['muon_lr' if kind=='muon' else 'lr'];inner.step()

    def state_dict(self):
        state=super().state_dict()
        completed=int(self.counter.detach().cpu())
        scale=lr_scale(completed,self.total_steps,self.settings)
        for kind in ['muon','adamw']:
            for group in state[kind]['param_groups']:
                group['lr']=group['base_lr']*scale
        return state


def strict_restore_model(model,state):
    _schema(state,model.state_dict(),'TPU checkpoint model')
    model.load_state_dict(state,strict=True)


def validate_optimizer_state(model,settings,state):
    """Validate portable saved slots using the native optimizer and role checks."""
    from week2.optim import build_optimizer
    from week2.growth_optimizer import audit_optimizer
    optimizer=build_optimizer(model,settings)
    optimizer.load_state_dict(state)
    audit_optimizer(model,optimizer)
    return optimizer
