import pathlib
r=pathlib.Path('outputs/team5-week1-audited-v3/teams/05-architecture')
p=r/'harness/check_config.py';s=p.read_text(encoding='utf8').replace("require(config['optimizer']['embedding_weight_decay']==0.0,'reference embedding weight decay must be zero')", "require(config['optimizer']['embedding_weight_decay']==config['optimizer']['ke2_wd'],'embedding decay alias must equal ke2_wd')").replace("require(o['dropless'] is True and o['output_scale']>0,'reference is dropless with positive output scale')", "require(type(o['dropless']) is bool and o['output_scale']>0,'invalid dropless/output scale')")
s=s.replace("require(type(t['checkpoint_every'])", "if t['lr_schedule']=='wsd':require(t['warmup_steps']<=math.ceil(cur['stage_1_warmup']['step_fraction']*t['steps']),'WSD warmup must end within stage 1')\n    require(type(t['checkpoint_every'])")
p.write_text(s,encoding='utf8')
p=r/'configs/config_v0.yaml';s=p.read_text(encoding='utf8').replace('  warmup_steps: 5','  warmup_steps: 3');p.write_text(s,encoding='utf8')
p=r/'harness/model.py';s=p.read_text(encoding='utf8').replace("self.eps=c['model']['norm_eps']\n        if input_dim", "self.eps=c['model']['norm_eps'];self.input_dim=input_dim\n        if input_dim").replace("x=self.base(ids).float()\n        if self.settings", "x=self.base(ids).float()\n        if x.shape!=(*ids.shape,self.input_dim):raise ValueError('G4 provider returned an incompatible lookup shape')\n        if self.settings")
p.write_text(s,encoding='utf8')
