import json,pathlib,sys,yaml
r=pathlib.Path('outputs/team5-week1-audited/teams/05-architecture');sys.path.insert(0,str(r/'harness'));from source_audit import audit_text
c=yaml.safe_load((r/'configs/config_v0.yaml').read_text())
paths=[x['setting'] for x in audit_text((r/'configs/config_v0.yaml').read_text())]
(r/'harness/schema_fields.json').write_text(json.dumps(paths,indent=2))
p=r/'harness/check_config.py';s=p.read_text();s=s.replace("config=yaml.safe_load(text); effective={r['setting']:r for r in rows}","config=yaml.safe_load(text); effective={r['setting']:r for r in rows}\n    expected=set(json.loads((ROOT/'harness/schema_fields.json').read_text()))\n    if set(effective)!=expected:raise ValueError('Schema fields missing/unknown: '+str(sorted(set(effective)^expected)))")
s=s.replace("require(config['optimizer']['policy'] in", "require(config['optimizer']['embedding_weight_decay']==0.0,'reference embedding weight decay must be zero')\n    require(config['optimizer']['policy'] in")
p.write_text(s)
