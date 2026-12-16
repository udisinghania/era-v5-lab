from pathlib import Path
import yaml,json
T=Path('outputs/g5-week2-harness/teams/05-architecture');D=T/'configs/week2'
def emit(path,data,source):
 raw=yaml.safe_dump(data,sort_keys=False,width=120)
 # Attach provenance to mapping and sequence lines in these reviewable configs.
 lines=[line+'  # source: '+source for line in raw.splitlines()]
 path.write_text('\n'.join(lines)+'\n',encoding='utf8')
for name,w,l,h,kv,e,ff,ctx,steps,cap in [('t1',256,6,4,2,8,512,1024,245,30),('t2',512,8,8,2,16,768,2048,1221,90),('t3',640,10,10,2,16,896,2048,1221,120)]:
 c={'intended':{'profile':name.upper(),'source_commit':'5730f972c614619206359937c9befbacb3cb4af6','status':'baseline_choices_pending'},
 'model':{'vocab_size':131072,'n_embd':w,'n_layer':l,'n_head':h,'n_kv_head':kv,'block_size':ctx,'embedding':'g4_raw_ke','ke_max_pos':32,'activation':'swiglu','position':'rope','rope_theta':None,'rotary_fraction':1.0,'norm_eps':None,'head_mode':None,'tie_embeddings':None,'head_weight_chunk_size':512,'reversible':None,'mtp':None,'mtp_weight':None,'attn_impl':'eager','ce_impl':'torch','moe':{'num_experts':e,'top_k':2,'num_shared':1,'ffn_hidden':ff,'bias':None,'dispatch':'loop','bias_gamma':0.0}},
 'optim':{'name':'adamw','lr':None,'betas':[0.9,0.999],'eps':1e-8,'weight_decay':0.0,'schedule':'constant'},
 'run':{'seed':1234,'batch_size':8,'micro_batch_size':1,'dtype':'bf16','steps':steps,'grad_clip':1.0,'eval_every_steps':50,'compile':False,'max_time_min':cap,'flush_every_steps':10},
 'approval':{'status':'pending','reference':None},'evaluation':{'boundary_policy':'bos_then_all_text_tokens_document_isolated','approved':False}}
 emit(D/f'{name}.yaml',c,'TSAI test sizes and G5 plan 5730f97; nulls are unresolved choices; new runtime knobs documented in HARNESS_WEEK2.md')
smoke={'approval':{'status':'smoke_only','reference':'G5 implementation check; NOT an approved experimental baseline'},'model':{'rope_theta':10000.0,'norm_eps':1e-6,'head_mode':'untied_dense','tie_embeddings':False,'reversible':False,'mtp':False,'mtp_weight':0.0,'moe':{'bias':False}},'evaluation':{'approved':False}}
emit(D/'smoke_resolution.yaml',smoke,'G5 provisional smoke fixture choices; no quality result or production recommendation')
p=T/'harness/week2/config.py'
p.write_text('''"""G5-owned runtime configs plus translation of lead arm-only changes."""
from pathlib import Path
import copy
import math
import yaml

PROFILES={"T1":(256,6,4,2,8,512,1024,245),"T2":(512,8,8,2,16,768,2048,1221),"T3":(640,10,10,2,16,896,2048,1221)}

def merge(a,b):
    out=copy.deepcopy(a)
    for k,v in b.items():out[k]=merge(out[k],v) if isinstance(v,dict) and isinstance(out.get(k),dict) else copy.deepcopy(v)
    return out

class UniqueLoader(yaml.SafeLoader):pass

def _mapping(loader,node,deep=False):
    out={}
    for k,v in node.value:
        key=loader.construct_object(k,deep=deep)
        if key in out:raise ValueError("Duplicate YAML key: "+str(key))
        out[key]=loader.construct_object(v,deep=deep)
    return out
UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,_mapping)

def load(path,seen=None):
    path=Path(path).resolve();seen=set() if seen is None else set(seen)
    if path in seen:raise ValueError("Config inheritance cycle")
    seen.add(path)
    obj=yaml.load(path.read_text(encoding="utf8"),Loader=UniqueLoader)
    if not isinstance(obj,dict):raise ValueError("Config must be mapping")
    parent=obj.pop("inherit",None)
    return merge(load(path.parent/parent,seen),obj) if parent else obj

def apply_arm(cfg,path):
    """Read only the lead-owned override chain above t1/t2/t3; don't inherit G6 defaults."""
    path=Path(path).resolve();parts=[];seen=set()
    while path.stem not in ["t1","t2","t3"]:
        if path in seen:raise ValueError("Arm inheritance cycle")
        seen.add(path);obj=yaml.load(path.read_text(encoding="utf8"),Loader=UniqueLoader)
        parent=obj.pop("inherit",None)
        if not parent:raise ValueError("Arm must inherit a lead t1/t2/t3 profile")
        obj.pop("intended",None)
        # Only existing lead arm fields are accepted, not broad silent model swaps.
        for key in obj:
            if key not in ["optim","model","run"]:raise ValueError("Unsupported arm section: "+key)
        if set(obj.get("model",{}))-{"moe"}:raise ValueError("Unsupported model arm override")
        if set(obj.get("model",{}).get("moe",{}))-{ "num_experts","num_shared","top_k"}:raise ValueError("Unsupported MoE arm override")
        if set(obj.get("optim",{}))-{ "name","lr","muon_lr","weight_decay"}:raise ValueError("Unsupported optimizer arm override")
        if set(obj.get("run",{}))-{ "seed"}:raise ValueError("Unsupported run arm override")
        parts.append(obj);path=(path.parent/parent).resolve()
    if cfg["intended"]["profile"].lower()!=path.stem:raise ValueError("Arm/profile mismatch")
    for part in reversed(parts):cfg=merge(cfg,part)
    return cfg

def validate(c):
    errors=[];m=c["model"];r=c["run"];e=m["moe"];o=c["optim"]
    def positive(v):return type(v) is int and v>0
    def number(v):return type(v) in (float,int) and math.isfinite(v)
    for k in ["vocab_size","block_size","n_layer","n_head","n_kv_head","n_embd"]:
        if not positive(m.get(k)):errors.append("model."+k+" must be positive integer")
    for k in ["num_experts","top_k","ffn_hidden"]:
        if not positive(e.get(k)):errors.append("model.moe."+k+" must be positive integer")
    for k in ["batch_size","micro_batch_size","steps","eval_every_steps","flush_every_steps"]:
        if not positive(r.get(k)):errors.append("run."+k+" must be positive integer")
    if errors:return errors
    if m["n_embd"]%m["n_head"] or m["n_head"]%m["n_kv_head"]:errors.append("Invalid GQA geometry")
    if (m["n_embd"]//m["n_head"])%2:errors.append("RoPE needs even head dim")
    if not 1<=e["top_k"]<=e["num_experts"] or type(e["num_shared"]) is not int or e["num_shared"]<0:errors.append("Invalid experts")
    if e.get("bias") is not False:errors.append("Only explicit bias-free expert implementation is supported; pending/bias=true must not be ignored")
    if e.get("dispatch")!="loop" or e.get("bias_gamma")!=0.0:errors.append("Only loop dispatch without dynamic router bias is supported")
    if m.get("activation")!="swiglu" or m.get("position")!="rope":errors.append("Week2 requires SwiGLU/RoPE")
    if not number(m.get("rope_theta")) or m["rope_theta"]<=0:errors.append("Explicit positive RoPE theta required")
    if not number(m.get("norm_eps")) or not 0<m["norm_eps"]<1:errors.append("Explicit norm epsilon required")
    if m.get("rotary_fraction")!=1.0:errors.append("Partial rotary not implemented")
    if m.get("reversible") is not False:errors.append("Reversibility unresolved or unsupported; must be explicit false")
    if type(m.get("mtp")) is not bool:errors.append("MTP must be explicitly true/false")
    if not number(m.get("mtp_weight")) or m["mtp_weight"]<0:errors.append("Explicit finite nonnegative MTP weight required")
    if m.get("mtp") is False and m.get("mtp_weight")!=0.0:errors.append("MTP off requires weight 0")
    if m.get("ce_impl")!="torch" or m.get("attn_impl")!="eager":errors.append("Only eager attention/torch CE implemented")
    if m.get("head_mode") not in ["projected_ke2_tied","untied_dense"]:errors.append("Output-head contract unresolved/unsupported")
    if m.get("tie_embeddings") is not (m.get("head_mode")=="projected_ke2_tied"):errors.append("Head mode and tying must agree explicitly")
    if r["batch_size"]%r["micro_batch_size"]:errors.append("Batch not divisible by microbatch")
    if o.get("name")!="adamw":errors.append("Muon backend is an EXP-2 integration dependency, never replaced silently")
    if o.get("schedule")!="constant":errors.append("Only lead's constant schedule supported")
    if not number(o.get("lr")) or o["lr"]<=0:errors.append("Explicit finite positive arm LR required")
    if r.get("dtype") not in ["fp32","bf16"]:errors.append("Unsupported precision")
    if r.get("compile") is not False:errors.append("Compiled backend not verified")
    if not number(r.get("grad_clip")) or r["grad_clip"]<=0:errors.append("Invalid gradient clip")
    if not number(r.get("max_time_min")) or r["max_time_min"]<=0:errors.append("Invalid time cap")
    return errors
''',encoding='utf8')
# Align model field with the G6 proposed absolute-width interface.
p=T/'harness/week2/model.py';s=p.read_text().replace('m["expert_ffn_size"]','m["moe"]["ffn_hidden"]')
s=s.replace('self.theta=m.get("rope_theta",10000.0)','self.theta=m["rope_theta"]')
s=s.replace('m.get("norm_eps",1e-6)','m["norm_eps"]')
s=s.replace('self.head=None if m["head_mode"]','self.mtp_head=nn.Linear(m["n_embd"],m["vocab_size"],bias=False) if m["mtp"] else None\n        self.head=None if m["head_mode"]')
s=s.replace('    def forward(self,ids,valid):\n        h=self.hidden(ids,valid)','    def forward(self,ids,valid,return_mtp=False):\n        h=self.hidden(ids,valid)')
s=s.replace('        return F.linear(h,weight)\n    def parameter_count','        ntp=F.linear(h,weight)\n        return (ntp,self.mtp_head(h) if self.mtp_head is not None else None) if return_mtp else ntp\n    def parameter_count')
p.write_text(s,encoding='utf8')
print('Explicit G5 runtime profiles and lead-arm translation updated')
