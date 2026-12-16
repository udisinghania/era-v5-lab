"""Own FP32 Muon reference plus explicit AdamW groups for torch 2.5.1.
Algorithm source: PyTorch 2.9 Muon docs, original rectangular scaling.
No BF16 orthogonalization, fused kernels or optimizer-state sharding claimed.
"""
import math
import torch
from model import RMSNorm

class ReferenceMuon(torch.optim.Optimizer):
 def __init__(self,params,c):
  super().__init__(params,dict(lr=c['learning_rate'],peak_lr=c['learning_rate'],weight_decay=c['weight_decay'],momentum=c['momentum'],nesterov=c['nesterov'],ns_steps=c['ns_steps'],eps=c['eps']))
 @torch.no_grad()
 def step(self,closure=None):
  if closure is not None:raise ValueError('Closures not supported by reference Muon')
  for group in self.param_groups:
   for p in group['params']:
    if p.ndim!=2:raise ValueError('Muon received non-matrix')
    if p.grad is None:raise ValueError('Missing gradient for assigned Muon parameter')
    g=p.grad.float();state=self.state[p]
    if 'momentum' not in state:state['momentum']=torch.zeros_like(g)
    buf=state['momentum'];buf.mul_(group['momentum']).add_(g)
    z=g+group['momentum']*buf if group['nesterov'] else buf.clone()
    transposed=z.shape[0]>z.shape[1]
    if transposed:z=z.T
    z=z/(z.norm()+group['eps'])
    for _ in range(group['ns_steps']):
     a=z@z.T;z=3.4445*z+(-4.775*a+2.0315*(a@a))@z
    if transposed:z=z.T
    z=z*math.sqrt(max(1,p.shape[0]/p.shape[1]))
    if not torch.isfinite(z).all():raise RuntimeError('Nonfinite Muon update')
    p.mul_(1-group['lr']*group['weight_decay']).add_(z,alpha=-group['lr'])

def build_optimizers(model,c):
 norm={id(p) for mod in model.modules() if isinstance(mod,RMSNorm) for p in mod.parameters(recurse=False)}
 groups={'muon':[],'adamw_decay':[],'adamw_no_decay':[]};names={k:[] for k in groups}
 for name,p in model.named_parameters():
  if not p.requires_grad:continue
  reserved=name.startswith('embedding.') or name.startswith('head.') or id(p) in norm or name.endswith('.bias')
  key='muon' if c['policy']=='muon_adamw' and p.ndim==2 and not reserved else 'adamw_no_decay' if id(p) in norm or name.endswith('.bias') or name.startswith('embedding.') else 'adamw_decay'
  groups[key].append(p);names[key].append(name)
 all_params=[p for values in groups.values() for p in values];expected=[p for p in model.parameters() if p.requires_grad]
 if len(all_params)!=len(expected) or len({id(p) for p in all_params})!=len(expected) or {id(p) for p in all_params}!={id(p) for p in expected}:raise ValueError('Optimizer coverage/overlap error')
 adam=c['adamw'];opts=[];order=[]
 if groups['muon']:opts.append(ReferenceMuon(groups['muon'],c['muon']));order.append('muon')
 ag=[dict(params=groups[key],weight_decay=0.0 if key=='adamw_no_decay' else adam['weight_decay'],lr=adam['learning_rate'],peak_lr=adam['learning_rate']) for key in ['adamw_decay','adamw_no_decay'] if groups[key]]
 if ag:opts.append(torch.optim.AdamW(ag,betas=(adam['beta1'],adam['beta2']),eps=adam['eps'],foreach=False));order.append('adamw')
 names['optimizer_order']=order
 return opts,names

