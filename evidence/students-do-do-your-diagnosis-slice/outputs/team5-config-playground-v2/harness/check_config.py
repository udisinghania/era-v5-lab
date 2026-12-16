"""Strict JSON config/source validator for this isolated sandbox, not the YAML submission."""
import argparse,json,math,pathlib,sys

FIELDS={
'experiment':'name as_of status',
'model':'embedding embedding_mode token_byte_mapping vocab_size pos_dim hidden_size layers heads kv_heads experts top_k intermediate_size context_length attention_type position_encoding rope_theta attention_bias attention_dropout attention_gate normalization norm_position norm_eps expert_activation mlp_bias moe_type latent_dim shared_experts router_type router_precision router_weighting token_dropping residual_type reversible_backward reversible_merge output_head_type tie_word_embeddings logit_chunk_tokens init_std',
 'training':'seed global_batch micro_batch steps optimizer learning_rate beta1 beta2 eps weight_decay weight_decay_exclude gradient_clip router_aux_coefficient precision schedule warmup_steps decay_steps min_lr_ratio eval_every eval_windows deterministic attention_backend backend',
 'data':'objective loss_reduction ignore_index document_bounded eos_token_id pad_token_id',
 'logging':'flush_every gradient_norm update_weight_ratio router_counts finite_checks',
 'tokenizer':'identifier sha256'}
FIXED={
'model.embedding':'kronecker','model.embedding_mode':'dynamic','model.token_byte_mapping':'exact_bytelevel','model.vocab_size':131072,'model.pos_dim':32,'model.attention_type':'causal_softmax','model.position_encoding':'rope','model.attention_bias':False,'model.attention_dropout':0.0,'model.normalization':'rmsnorm','model.norm_position':'pre_norm','model.expert_activation':'swiglu','model.mlp_bias':False,'model.router_type':'linear','model.router_precision':'fp32','model.router_weighting':'selected_softmax_probability','model.token_dropping':False,'model.residual_type':'reversible','model.reversible_merge':'mean','model.output_head_type':'dense_linear','model.tie_word_embeddings':False,
 'training.optimizer':'adamw','training.precision':'fp32','training.schedule':'warmup_stable_decay','training.deterministic':True,'training.attention_backend':'math','training.weight_decay_exclude':['norm','bias'],
 'data.objective':'next_token_prediction','data.loss_reduction':'valid_token_mean','data.ignore_index':-100,'data.document_bounded':True,'data.eos_token_id':36,'data.pad_token_id':130726,
 'logging.gradient_norm':True,'logging.update_weight_ratio':True,'logging.router_counts':True,'logging.finite_checks':True,
 'tokenizer.identifier':'theschoolofai/BrahmicTokenizer-131K','tokenizer.sha256':'01d968a7970b029c071b29f060abf6104b66168dedf2ff3b1a0290a545739fff','experiment.as_of':'2026-10-25','experiment.status':'research_sandbox'}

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

def pairs_unique(pairs):
 d={}
 for k,v in pairs:
  if k in d:raise ValueError('Duplicate JSON key: '+k)
  d[k]=v
 return d

def audit(doc):
 errors=[];resolved={};count=0
 def error(p,msg):errors.append(p+': '+msg)
 if not isinstance(doc,dict):return {},['Root must be an object'],0
 registry=doc.get('_sources',{})
 if not isinstance(registry,dict):registry={};error('_sources','Must be source registry object')
 for key,s in registry.items():
  if not isinstance(s,dict) or not all(isinstance(s.get(k),str) and s[k].strip() for k in ('authority','reference')):error('_sources.'+key,'Missing authority/reference')
 for extra in set(doc)-{k.split('.')[0] for k in FIELDS}-{'_sources'}:error(extra,'Unknown section')
 for section,fields in FIELDS.items():
  obj=get_path(doc,section)
  if not isinstance(obj,dict):error(section,'Missing section');continue
  set_path(resolved,section,{})
  expected=set(fields.split()) | ({'adamw','muon'} if section=='optimizer' else set())
  for key in set(obj)-expected:error(section+'.'+key,'Unknown setting (not implemented)')
  for key in sorted(set(fields.split())):
   p=section+'.'+key;entry=obj.get(key);count+=1
   if not isinstance(entry,dict):error(p,'Expected {default, source}');continue
   if set(entry)-{'default','source'}:error(p,'Unknown entry properties')
   value=entry.get('default');src=entry.get('source')
   if value is None or isinstance(value,str) and not value.strip() or isinstance(value,(list,dict)) and not value:error(p,'MISSING_VALUE')
   if isinstance(value,float) and not math.isfinite(value):error(p,'Nonfinite value')
   if not isinstance(src,dict):error(p,'MISSING_SOURCE')
   else:
    ids=src.get('ids');reason=src.get('reason')
    if not isinstance(ids,list) or not ids or not all(isinstance(i,str) and i in registry for i in ids):error(p,'Source IDs missing or unknown')
    if not isinstance(reason,str) or not reason.strip():error(p,'Source reason missing')
   get_path(resolved,section)[key]=value
   if p in FIXED:
    target=FIXED[p]
    if value!=target or isinstance(target,bool) and type(value) is not bool:error(p,'Unsupported value; required '+repr(target))
 # Validate all runnable cross-field constraints, never allocate a model here.
 try:
  m=resolved['model'];t=dict(resolved['training']);l=resolved['logging'];opt=resolved['optimizer'];t.update(opt['adamw'])
  for section,keys in [('model','hidden_size layers heads kv_heads experts top_k intermediate_size context_length latent_dim logit_chunk_tokens'),('training','global_batch micro_batch steps eval_every eval_windows'),('logging','flush_every')]:
   for key in keys.split():
    v=resolved[section][key]
    if type(v) is not int or v<1:error(section+'.'+key,'Must be positive integer')
  for key in ['seed','warmup_steps','decay_steps']:
   if type(t[key]) is not int or t[key]<0:error('training.'+key,'Must be nonnegative integer')
  if type(m['shared_experts']) is not int or m['shared_experts']<0:error('model.shared_experts','Must be nonnegative integer')
  for sec,keys in [('model','rope_theta norm_eps init_std'),('training','learning_rate eps gradient_clip')]:
   for key in keys.split():
    v=t[key] if sec=='training' else resolved[sec][key]
    if type(v) not in (int,float) or not math.isfinite(v) or v<=0:error(sec+'.'+key,'Must be finite positive number')
  for key in ['beta1','beta2']:
   if type(t[key]) not in (int,float) or not 0<=t[key]<1:error('training.'+key,'Must be in [0,1)')
  for key in ['weight_decay','router_aux_coefficient']:
   if type(t[key]) not in (int,float) or not math.isfinite(t[key]) or t[key]<0:error('training.'+key,'Must be finite nonnegative number')
  if type(t['min_lr_ratio']) not in (int,float) or not 0<=t['min_lr_ratio']<=1:error('training.min_lr_ratio','Must be in [0,1]')
  if m['attention_gate'] not in ['none','headwise_sigmoid']:error('model.attention_gate','Unsupported gate')
  if m['moe_type'] not in ['standard','latent']:error('model.moe_type','Unsupported MoE')
  if m['reversible_backward'] not in ['autograd','reconstruct']:error('model.reversible_backward','Unsupported backward')
  if t['schedule'] not in ['constant','warmup_stable_decay']:error('training.schedule','Unsupported schedule')
  if m['residual_type'] not in ['standard','reversible']:error('model.residual_type','Unsupported mechanism; midpoint contract unresolved')
  if m['residual_type']=='standard' and m['reversible_backward']!='autograd':error('model.reversible_backward','Standard residuals require autograd')
  if opt['policy'] not in ['adamw','muon_adamw']:error('optimizer.policy','Unsupported optimizer policy')
  mu=opt['muon']
  for key in ['learning_rate','eps']:
   if type(mu[key]) not in (int,float) or not math.isfinite(mu[key]) or mu[key]<=0:error('optimizer.muon.'+key,'Must be finite positive')
  if type(mu['weight_decay']) not in (int,float) or not math.isfinite(mu['weight_decay']) or mu['weight_decay']<0:error('optimizer.muon.weight_decay','Must be finite nonnegative')
  if type(mu['momentum']) not in (int,float) or not 0<=mu['momentum']<1:error('optimizer.muon.momentum','Must be in [0,1)')
  if type(mu['nesterov']) is not bool:error('optimizer.muon.nesterov','Must be boolean')
  if type(mu['ns_steps']) is not int or not 1<=mu['ns_steps']<=20:error('optimizer.muon.ns_steps','Must be integer 1..20')
  if type(t['schedule_base_learning_rate']) not in (int,float) or not math.isfinite(t['schedule_base_learning_rate']) or t['schedule_base_learning_rate']<=0:error('training.schedule_base_learning_rate','Must be finite positive')
  if t['backend'] not in ['plain','ddp']:error('training.backend','Only plain/DDP supported')
  if m['hidden_size']%m['heads'] or (m['hidden_size']//m['heads'])%2:error('model.heads','Width divisible by heads; RoPE head width even')
  if m['heads']%m['kv_heads']:error('model.kv_heads','Must divide query heads')
  if not 1<=m['top_k']<=m['experts']:error('model.top_k','Must be between 1 and expert count')
  if m['moe_type']=='standard' and m['latent_dim']!=m['hidden_size']:error('model.latent_dim','Standard MoE requires full hidden width')
  if m['moe_type']=='latent' and not 0<m['latent_dim']<m['hidden_size']:error('model.latent_dim','Latent MoE requires smaller positive width')
  if t['warmup_steps']+t['decay_steps']>t['steps']:error('training.schedule','Warmup+decay exceeds total updates')
  if t['global_batch']%t['micro_batch']:error('training.global_batch','Must divide micro batch exactly')
 except (KeyError,TypeError,ZeroDivisionError):
  error('schema','Incomplete or incorrectly typed config prevents cross-field checks')
 return resolved,errors,count

def load_config(path):
 doc=json.loads(pathlib.Path(path).read_text(encoding='utf-8-sig'),object_pairs_hook=pairs_unique,parse_constant=lambda v: (_ for _ in ()).throw(ValueError('Invalid JSON constant: '+v)))
 c,errors,n=audit(doc)
 if errors:raise ValueError('\n'.join(errors))
 return c

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('config',nargs='?',default=str(pathlib.Path(__file__).resolve().parents[1]/'configs/config.json'));p.add_argument('--json',action='store_true');a=p.parse_args()
 try:
  doc=json.loads(pathlib.Path(a.config).read_text(encoding='utf-8-sig'),object_pairs_hook=pairs_unique);_,errors,n=audit(doc)
 except (OSError,ValueError) as e:print('CONFIG_ERROR:',e);return 2
 report=dict(settings=n,errors=errors,status='PASS' if not errors else 'FAIL')
 if a.json:print(json.dumps(report,indent=2))
 else:
  for e in errors:print(e)
  print(f'Checked {n} settings; {len(errors)} errors.')
 return 1 if errors else 0
if __name__=='__main__':sys.exit(main())
