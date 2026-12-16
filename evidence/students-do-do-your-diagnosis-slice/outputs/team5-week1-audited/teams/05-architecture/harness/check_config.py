"""Comment-aware YAML checker. Open production fields are errors, never waived."""
import argparse, copy, json, math, pathlib, sys
import yaml
from source_audit import audit_text
ROOT=pathlib.Path(__file__).resolve().parents[1]

def merge(a,b):
    for k,v in b.items():
        if k not in a: raise ValueError('Unknown override field: '+k)
        if isinstance(v,dict):
            if not isinstance(a[k],dict): raise ValueError('Override type mismatch: '+k)
            merge(a[k],v)
        else:a[k]=v
    return a

def load_config(path,override=None):
    text=pathlib.Path(path).read_text(encoding='utf-8-sig'); rows=audit_text(text)
    config=yaml.safe_load(text); effective={r['setting']:r for r in rows}
    expected=set(json.loads((ROOT/'harness/schema_fields.json').read_text()))
    if set(effective)!=expected:raise ValueError('Schema fields missing/unknown: '+str(sorted(set(effective)^expected)))
    if override:
        extra=pathlib.Path(override).read_text(encoding='utf-8-sig')
        for row in audit_text(extra):
            if row['setting'] not in effective:raise ValueError('Unknown override: '+row['setting'])
            effective[row['setting']]=row
        merge(config,yaml.safe_load(extra))
    # Missing source in BASE is never repaired by an overlay.
    errors=[r['setting']+': MISSING_SOURCE in base' for r in rows if 'MISSING_SOURCE' in r['issues']]
    errors += [r['setting']+': '+','.join(r['issues']) for r in effective.values() if r['issues']]
    if errors:return config,sorted(set(errors))
    m=config['model'];a=config['attention'];e=config['embedding'];o=config['moe'];t=config['training'];v=config['tokenizer']
    def require(ok,message):
        if not ok:errors.append(message)
    require(config['meta']['schema_version']==1 and config['meta']['profile'] in ('production_open','tiny_reference'),'unsupported schema/profile')
    def check_scalars(obj,path=''):
        for key,value in obj.items():
            name=path+'.'+key if path else key
            if isinstance(value,dict):check_scalars(value,name)
            elif isinstance(value,float):require(math.isfinite(value),name+' must be finite')
    check_scalars(config)
    for value in [m['norm_gain'],a['qk_norm'],a['bias'],o['normalize_selected_weights'],o['dropless'],config['output']['tie_embeddings'],config['optimizer']['muon']['nesterov'],config['telemetry']['enabled'],config['telemetry']['logit_lens']]:require(type(value) is bool,'boolean setting has wrong type')
    for name,value in [('hidden_size',m['hidden_size']),('num_layers',m['num_layers']),('query_heads',a['query_heads']),('kv_heads',a['kv_heads']),('head_dim',a['head_dim']),('experts',o['num_experts']),('top_k',o['num_experts_per_tok']),('sequence_length',t['sequence_length']),('steps',t['steps']),('batch_size',t['batch_size']),('routed_ffn',o['routed_intermediate_size']),('shared_ffn',o['shared_intermediate_size']),('latent_size',o['latent_size'])]:
        require(type(value) is int and value>0,name+' must be a positive integer')
    if errors:return config,errors
    require(m['hidden_size']==a['query_heads']*a['head_dim'],'hidden_size must equal query_heads * head_dim')
    require(a['query_heads']%a['kv_heads']==0,'GQA query_heads must divide by kv_heads')
    require(a['head_dim']%2==0,'RoPE head_dim must be even')
    require(o['num_experts_per_tok']<=o['num_experts'],'top_k exceeds expert count')
    require(type(o['shared_experts']) is int and o['shared_experts']>=0,'shared_experts must be nonnegative integer')
    require(v['pad_multiple'] in (64,128),'vocab pad_multiple must be 64 or 128')
    require(v['padded_vocab_size']==((v['vocab_size']+v['pad_multiple']-1)//v['pad_multiple'])*v['pad_multiple'],'invalid padded vocabulary')
    for key in ['bos_id','eos_id','pad_id']:require(0<=v[key]<v['vocab_size'],key+' out of vocabulary')
    require(e['output_dim']==m['hidden_size']==e['ke2']['output_dim'],'KE output shape incompatible with model width')
    require(e['ke2']['layout']=='batch_sequence_hidden' and e['ke2']['adapter']=='none','unsupported KE layout/adapter')
    require(e['ke2']['status'] in ('pending_g4','reference_only','delivered'),'invalid KE2 status')
    require(e['type']=='kronecker' and e['implementation']=='reference_v1','only reference Kronecker v1 executable; KE2 integration requires adapter review')
    if config['meta']['profile']=='production_open':require(e['ke2']['status']=='delivered','production KE2 contract not delivered')
    require(t['precision']=='fp32','only fp32 reference precision implemented; bf16/fp8 require separate validation')
    require(0<m['norm_eps']<=0.001,'norm_eps out of stable reference bounds')
    require(config['optimizer']['embedding_weight_decay']==0.0,'reference embedding weight decay must be zero')
    require(config['optimizer']['policy'] in ('adamw','muon_adamw'),'unsupported optimizer policy')
    ad=config['optimizer']['adamw'];mu=config['optimizer']['muon']
    require(0<ad['eps']<=0.001 and 0<mu['eps']<=0.001,'optimizer epsilon out of bounds')
    require(type(mu['ns_steps']) is int and mu['ns_steps']>0 and 0<=mu['momentum']<1,'invalid Muon iterations/momentum')
    require(ad['weight_decay']>=0 and mu['weight_decay']>=0,'negative weight decay')
    require(0<=ad['beta1']<1 and 0<=ad['beta2']<1,'AdamW betas invalid')
    require(ad['learning_rate']>0 and mu['learning_rate']>0,'learning rates must be positive')
    require(m['residual']=='standard','midpoint/reversible is not implemented by this reference harness')
    require(m['norm_type']=='rmsnorm' and m['norm_position']=='pre','unsupported normalization option')
    require(o['activation']=='swiglu' and o['router_score_function']=='softmax','unsupported expert/router function')
    require(m['norm_gain'] and a['qk_norm'],'reference requires norm gains and QK normalization')
    require(a['type']=='gqa' and a['dropout']==0 and a['bias'] is False,'unsupported reference attention option')
    require(a['rope_theta']>1,'rope_theta must exceed one')
    require(o['type'] in ('standard','latent'),'unsupported MoE type')
    require(o['dropless'] is True and o['output_scale']>0,'reference is dropless with positive output scale')
    require(o['aux_coefficient']>=0 and o['router_z_coefficient']>=0,'negative router loss coefficient')
    require(config['output']['logit_z_coefficient']>=0 and config['output']['loss_chunk_tokens']>0,'invalid output loss settings')
    require(config['output']['tie_embeddings'] is False,'Kronecker reference requires untied output head')
    require(t['gradient_clip']>0 and 0<=t['warmup_steps']<=t['steps'],'invalid clipping/warmup')
    for key in ['eval_every','flush_every']:require(type(t[key]) is int and t[key]>0,key+' must be positive')
    for key in ['every_steps','logit_lens_every_steps']:require(type(config['telemetry'][key]) is int and config['telemetry'][key]>0,'invalid telemetry cadence')
    require(config['data']['mode'] in ('fixed_smoke_fixture','jsonl'),'unsupported data mode')
    require(config['data']['bpb_denominator']=='raw_utf8_bytes' and config['data']['document_attention']=='isolated' and config['data']['loss_normalization']=='valid_tokens','unsupported data accounting')
    return config,errors

def main():
    p=argparse.ArgumentParser();p.add_argument('config',nargs='?',default=ROOT/'configs/config_v0.yaml');p.add_argument('--override');p.add_argument('--resolved-out');args=p.parse_args()
    try:c,errors=load_config(args.config,args.override)
    except (ValueError,TypeError,KeyError,OSError,yaml.YAMLError,ZeroDivisionError) as exc:errors=['CONFIG_ERROR: '+str(exc)];c=None
    for err in errors:print(err)
    print(f'{len(errors)} errors')
    if not errors and args.resolved_out:pathlib.Path(args.resolved_out).write_text(json.dumps(c,indent=2),encoding='utf8')
    return int(bool(errors))
if __name__=='__main__':sys.exit(main())
