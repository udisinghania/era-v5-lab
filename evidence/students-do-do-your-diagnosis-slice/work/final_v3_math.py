import pathlib
r=pathlib.Path('outputs/team5-week1-audited-v3/teams/05-architecture')
p=r/'harness/model.py';s=p.read_text(encoding='utf8').replace("self.qnorm=RMSNorm(self.hd,c['model']['norm_eps']);self.knorm=RMSNorm(self.hd,c['model']['norm_eps'])", "self.qnorm=RMSNorm(self.hd,c['model']['norm_eps']) if a['use_qk_norm'] else nn.Identity();self.knorm=RMSNorm(self.hd,c['model']['norm_eps']) if a['use_qk_norm'] else nn.Identity()")
s=s.replace('x,a,z,stats=block(x,valid,telemetry,self.hooks,layer,position_ids,document_ids);aux.append(a);zs.append(z)', "x,a,z,stats=block(x,valid,telemetry,self.hooks,layer,position_ids,document_ids)\n            if isinstance(block.moe,MoE):aux.append(a);zs.append(z)")
s=s.replace('return nll,n,torch.stack(aux).mean(),torch.stack(zs).mean(),z/n,layers', "return nll,n,torch.stack(aux).mean() if aux else nll*0,torch.stack(zs).mean() if zs else nll*0,z/n,layers")
p.write_text(s,encoding='utf8')
p=r/'harness/train.py';s=p.read_text(encoding='utf8').replace("model.eval();total=0.;tokens=0;bytes_=0;old=[block.attn.theta for block in model.blocks]", "model.eval();total=0.;tokens=0;bytes_=0;old=[block.attn.theta for block in model.blocks];temperatures=[(module,module.temperature) for module in model.modules() if isinstance(module,MoE)]\n  for module,_ in temperatures:module.temperature=c['data_curriculum']['stage_3_anneal']['router_temperature'] if c['data_curriculum']['enabled'] else 1.")
s=s.replace('   model.train()\n  if not tokens', '   for module,temperature in temperatures:module.temperature=temperature\n   model.train()\n  if not tokens')
p.write_text(s,encoding='utf8')
