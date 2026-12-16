import pathlib,sys,json
r=pathlib.Path('outputs/team5-week1-audited-v2/teams/05-architecture')
p=r/'configs/config_v0.yaml';s=p.read_text(encoding='utf8').replace('  implementation: "reference_v1"','  output_scale: 1.0  # source: G5 explicit Kronecker output scaling control; compare 1 vs sqrt(hidden_size) independently\n  implementation: "reference_v1"');p.write_text(s,encoding='utf8')
p=r/'harness/model.py';s=p.read_text(encoding='utf8').replace('x=self.embedding(ids);aux=[]','x=self.embedding(ids)*self.c[\'embedding\'][\'output_scale\'];aux=[]');s=s.replace("stats['explain/sae']={point:metrics for (point,index),metrics in self.hooks.metrics.items() if index==layer}","stats['explain/sae']=[dict(tap_point=point,**{'explain/sae_'+key:value for key,value in metrics.items()}) for (point,index),metrics in self.hooks.metrics.items() if index==layer]");p.write_text(s,encoding='utf8')
p=r/'harness/check_config.py';s=p.read_text(encoding='utf8').replace("require(e['output_dim']==", "require(e['output_scale']>0,'embedding output_scale must be positive')\n    require(e['output_dim']==");p.write_text(s,encoding='utf8')
sys.path.insert(0,str(r/'harness'));from source_audit import audit_text
(r/'harness/schema_fields.json').write_text(json.dumps([v['setting'] for v in audit_text((r/'configs/config_v0.yaml').read_text(encoding='utf8'))],indent=2))
