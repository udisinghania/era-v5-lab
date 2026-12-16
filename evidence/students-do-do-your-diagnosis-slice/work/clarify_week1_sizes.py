import pathlib,re,json,sys
r=pathlib.Path('outputs/team5-week1-audited/teams/05-architecture');p=r/'configs/config_v0.yaml';s=p.read_text(encoding='utf8')
for field in ['num_experts','num_experts_per_tok','shared_experts']:
 s=re.sub(r'(  '+field+r': )[^#\n]+# source:.*',r'\1null  # source: TSAI full-scale size injection 31 Oct; G6 benchmark topology is provided only in tiny override',s)
s=s.replace('  norm_gain: true', '  norm_type: "rmsnorm"  # source: G5 normalization variant; instructor accepted pre-norm placement, not a mandated norm type\n  norm_position: "pre"  # source: Instructor G6 accepted pre-norm architecture clarification\n  norm_gain: true')
s=s.replace('  type: "standard"', '  activation: "swiglu"  # source: Current user architecture requirement; G5 reference expert implementation\n  router_score_function: "softmax"  # source: G5 explicit router reference hypothesis, not production selection\n  type: "standard"')
p.write_text(s,encoding='utf8')
p=r/'configs/tiny_moe.yaml';s=p.read_text(encoding='utf8');s=s.replace('moe:\n','moe:\n  num_experts: 8  # source: Instructor G6 accepted tiny benchmark topology, not production size\n  num_experts_per_tok: 2  # source: Instructor G6 accepted tiny benchmark topology\n  shared_experts: 1  # source: Instructor G6 accepted tiny benchmark topology\n');p.write_text(s,encoding='utf8')
p=r/'harness/check_config.py';s=p.read_text(encoding='utf8');s=s.replace("require(m['norm_gain'] and a['qk_norm']", "require(m['norm_type']=='rmsnorm' and m['norm_position']=='pre','unsupported normalization option')\n    require(o['activation']=='swiglu' and o['router_score_function']=='softmax','unsupported expert/router function')\n    require(m['norm_gain'] and a['qk_norm']");p.write_text(s,encoding='utf8')
sys.path.insert(0,str(r/'harness'));from source_audit import audit_text
(r/'harness/schema_fields.json').write_text(json.dumps([x['setting'] for x in audit_text((r/'configs/config_v0.yaml').read_text(encoding='utf8'))],indent=2),encoding='utf8')
