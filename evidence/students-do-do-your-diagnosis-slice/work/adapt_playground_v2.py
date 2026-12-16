import pathlib
R=pathlib.Path('outputs/team5-config-playground-v2');p=R/'harness/check_config.py';s=p.read_text()
insert='''
# V2 adds nested optimizer choices without duplicating their settings in training.
FIELDS['model'] += ' norm_gain'
FIELDS['training']=' '.join(k for k in FIELDS['training'].split() if k not in ['optimizer','learning_rate','beta1','beta2','eps','weight_decay','weight_decay_exclude'])+' schedule_base_learning_rate'
FIELDS['optimizer']='policy'
FIELDS['optimizer.adamw']='learning_rate beta1 beta2 eps weight_decay exclude_from_decay'
FIELDS['optimizer.muon']='learning_rate momentum nesterov ns_steps eps weight_decay ns_dtype shape_scaling'
for key in ['training.optimizer','training.weight_decay_exclude','training.schedule','model.residual_type']:
 FIXED.pop(key,None)
FIXED.update({'model.norm_gain':True,'optimizer.adamw.exclude_from_decay':['norm','bias'],'optimizer.muon.ns_dtype':'fp32','optimizer.muon.shape_scaling':'original'})
def get_path(obj,path):
 for part in path.split('.'):
  if not isinstance(obj,dict):return None
  obj=obj.get(part)
 return obj

def set_path(obj,path,value):
 parts=path.split('.')
 for part in parts[:-1]:obj=obj.setdefault(part,{})
 obj[parts[-1]]=value
'''
s=s.replace('def pairs_unique(pairs):',insert+'\ndef pairs_unique(pairs):')
s=s.replace("set(doc)-set(FIELDS)-{'_sources'}","set(doc)-{k.split('.')[0] for k in FIELDS}-{'_sources'}")
s=s.replace("obj=doc.get(section)","obj=get_path(doc,section)")
s=s.replace("resolved[section]={}","set_path(resolved,section,{})")
s=s.replace("expected=set(fields.split())","expected=set(fields.split()) | ({'adamw','muon'} if section=='optimizer' else set())")
s=s.replace("for key in sorted(expected):","for key in sorted(set(fields.split())):")
s=s.replace("resolved[section][key]=value","get_path(resolved,section)[key]=value")
s=s.replace("m=resolved['model'];t=resolved['training'];l=resolved['logging']","m=resolved['model'];t=dict(resolved['training']);l=resolved['logging'];opt=resolved['optimizer'];t.update(opt['adamw'])")
s=s.replace("v=resolved[sec][key]","v=t[key] if sec=='training' else resolved[sec][key]")
s=s.replace("if t['backend'] not in ['plain','ddp']", "if t['schedule'] not in ['constant','warmup_stable_decay']:error('training.schedule','Unsupported schedule')\n  if m['residual_type'] not in ['standard','reversible']:error('model.residual_type','Unsupported mechanism; midpoint contract unresolved')\n  if m['residual_type']=='standard' and m['reversible_backward']!='autograd':error('model.reversible_backward','Standard residuals require autograd')\n  if opt['policy'] not in ['adamw','muon_adamw']:error('optimizer.policy','Unsupported optimizer policy')\n  mu=opt['muon']\n  for key in ['learning_rate','eps']:\n   if type(mu[key]) not in (int,float) or not math.isfinite(mu[key]) or mu[key]<=0:error('optimizer.muon.'+key,'Must be finite positive')\n  if type(mu['weight_decay']) not in (int,float) or not math.isfinite(mu['weight_decay']) or mu['weight_decay']<0:error('optimizer.muon.weight_decay','Must be finite nonnegative')\n  if type(mu['momentum']) not in (int,float) or not 0<=mu['momentum']<1:error('optimizer.muon.momentum','Must be in [0,1)')\n  if type(mu['nesterov']) is not bool:error('optimizer.muon.nesterov','Must be boolean')\n  if type(mu['ns_steps']) is not int or not 1<=mu['ns_steps']<=20:error('optimizer.muon.ns_steps','Must be integer 1..20')\n  if type(t['schedule_base_learning_rate']) not in (int,float) or not math.isfinite(t['schedule_base_learning_rate']) or t['schedule_base_learning_rate']<=0:error('training.schedule_base_learning_rate','Must be finite positive')\n  if t['backend'] not in ['plain','ddp']")
p.write_text(s)
p=R/'harness/model.py';s=p.read_text();s=s.replace("self.stack=ReversibleStack(m);", "self.stack=ReversibleStack(m) if m['residual_type']=='reversible' else StandardStack(m);")
s=s.replace("peak=t['learning_rate'];", "peak=t['schedule_base_learning_rate'];")
s=s.replace("if index<warm:return", "if t['schedule']=='constant':return peak\n if index<warm:return")
s+='''
class StandardStack(nn.Module):
 """Ordinary attention/MoE residuals using the same submodule names for ablations."""
 def __init__(self,m):super().__init__();self.blocks=nn.ModuleList([ReversibleBlock(m) for _ in range(m['layers'])])
 def forward(self,x,valid):
  auxs=[];routes=[]
  for b in self.blocks:
   x=x+b.f(x);y,a,r=b.g(x,valid);x=x+y;auxs.append(a);routes.append(r)
  return x,torch.stack(auxs).mean(),torch.stack(routes)
'''
p.write_text(s)
p=R/'harness/train.py';s=p.read_text().replace('from model import Model,parameter_groups,lr_at','from model import Model,lr_at\n    from optimizers import build_optimizers')
a=s.index('    groups,group_names=');b=s.index('    base=model',a)
s=s[:a]+"    optimizers,group_names=build_optimizers(model,c['optimizer'])\n"+s[b:]
s=s.replace("for group in optimizer.param_groups:group['lr']=learning_rate\n        optimizer.zero_grad(set_to_none=True)","for optimizer in optimizers:\n            for group in optimizer.param_groups:group['lr']=group['peak_lr']*learning_rate/t['schedule_base_learning_rate']\n            optimizer.zero_grad(set_to_none=True)")
s=s.replace('scaler.unscale_(optimizer)','for optimizer in optimizers:scaler.unscale_(optimizer)')
s=s.replace('scaler.step(optimizer);scaler.update()','for optimizer in optimizers:scaler.step(optimizer)\n        scaler.update()')
s=s.replace('learning_rate=learning_rate,gradient_norm_before_clip=',"learning_rate=learning_rate,optimizer_learning_rates={name:optimizer.param_groups[0]['lr'] for name,optimizer in zip(group_names['optimizer_order'],optimizers)},gradient_norm_before_clip=")
p.write_text(s)
