import pathlib
r=pathlib.Path('outputs/team5-week1-audited-v2/teams/05-architecture')
p=r/'harness/model.py';s=p.read_text(encoding='utf8').replace("stats['explain/sae']=[dict(tap_point=point,**{'explain/sae_'+key:value for key,value in metrics.items()}) for (point,index),metrics in self.hooks.metrics.items() if index==layer]", "stats['explain/sae']=[dict(tap_point=point,**{'explain/sae_'+key:value for key,value in metrics.items()}) for (point,index),metrics in self.hooks.metrics.items() if index==layer]\n            if not self.c['explainability']['enabled']:\n                for key in list(stats):\n                    if key.startswith('explain/'):stats.pop(key)")
p.write_text(s,encoding='utf8')
p=r/'harness/train.py';s=p.read_text(encoding='utf8').replace("    (out/'manifest.json').write_text", "    probe_config=c['explainability']['sae_probe']\n    manifest['sae_checkpoint_sha256']=sha256(probe_config['weights_path']) if probe_config['enabled'] and probe_config['kind']=='trained_topk' else None\n    (out/'manifest.json').write_text")
p.write_text(s,encoding='utf8')
p=r/'harness/check_config.py';s=p.read_text(encoding='utf8').replace("require(type(xai['tap_every_steps'])", "require(xai['track_perplexity_and_bpb'] is True,'PPL/BPB are mandatory first-class metrics in this schema')\n    require(type(xai['tap_every_steps'])")
p.write_text(s,encoding='utf8')
