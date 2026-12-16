import pathlib
p=pathlib.Path('outputs/team5-week1-audited-v2/teams/05-architecture/harness/model.py');s=p.read_text(encoding='utf8')
s=s.replace('def forward(self,x,valid):\n        logits=self.router', 'def forward(self,x,valid,hooks=None,layer=0):\n        logits=self.router')
s=s.replace("logits=self.router(x).float();p=logits.softmax(-1);", "logits=self.router(x).float()\n        if hooks is not None:hooks.capture('moe_router_logits',layer,logits,valid)\n        p=logits.softmax(-1);")
s=s.replace("'moe/dropped_token_ratio':0.0", "'moe/dropped_token_ratio':0.0,'moe/dead_expert_count':int(counts.eq(0).sum()),'moe/router_z_loss':float(router_z.detach())")
old='''    def forward(self,x,valid,telemetry):
        before=x;xatt,stats=self.attn(self.n1(x),valid,telemetry);x=x+xatt;out,aux,z,routing=self.moe(self.n2(x),valid);x=x+out;stats.update(routing)'''
new='''    def forward(self,x,valid,telemetry,hooks=None,layer=0):
        before=x;xatt,stats=self.attn(self.n1(x),valid,telemetry);x=x+xatt
        if hooks is not None:hooks.capture('resid_mid',layer,x,valid)
        out,aux,z,routing=self.moe(self.n2(x),valid,hooks,layer)
        if hooks is not None:hooks.capture('mlp_out',layer,out,valid)
        x=x+out;stats.update(routing)'''
assert old in s;s=s.replace(old,new)
s=s.replace("super().__init__();self.c=c;d=c['model']['hidden_size']", "super().__init__();self.c=c;self.hooks=ActivationHookManager(c['explainability']);d=c['model']['hidden_size']")
s=s.replace("valid=labels.ne(-100);x=self.embedding(ids);aux=[];zs=[];layers=[]", "valid=labels.ne(-100);self.hooks.begin(telemetry);x=self.embedding(ids);aux=[];zs=[];layers=[];lens_states=[]")
s=s.replace("for block in self.blocks:\n            x,a,z,stats=block(x,valid,telemetry);", "for layer,block in enumerate(self.blocks):\n            x,a,z,stats=block(x,valid,telemetry,self.hooks,layer);")
s=s.replace("if lens:\n                with torch.no_grad():", "if lens:\n                lens_states.append(x.detach())\n                with torch.no_grad():")
s=s.replace("        nll,z=self.losses(self.norm(x).flatten(0,1),labels.flatten());n=valid.sum()", """        if lens:
            with torch.no_grad():
                final=self.norm(x).detach().flatten(0,1);flat_valid=valid.flatten();chunk=self.c['output']['loss_chunk_tokens'];vocab=self.c['tokenizer']['vocab_size']
                for layer,state in enumerate(lens_states):
                    intermediate=self.norm(state).flatten(0,1);kl=final.new_zeros(())
                    for start in range(0,len(final),chunk):
                        target=self.head(final[start:start+chunk]).float()[:,:vocab].log_softmax(-1)
                        current=self.head(intermediate[start:start+chunk]).float()[:,:vocab].log_softmax(-1)
                        kl=kl+((target.exp()*(target-current)).sum(-1)*flat_valid[start:start+chunk]).sum()
                    layers[layer]['explain/logit_lens_kl']=float(kl/valid.sum())
        for layer,stats in enumerate(layers):
            if not self.c['explainability']['track_residual_cosine_sim']:stats.pop('residual/input_output_cosine',None)
            if not self.c['explainability']['track_attention_entropy']:stats.pop('attention/entropy_per_head',None)
            if not self.c['explainability']['track_moe_router_metrics']:
                for key in list(stats):
                    if key.startswith('moe/'):stats.pop(key)
            aliases={'residual/input_output_cosine':'explain/residual_cosine','residual/l2_mean':'explain/residual_l2','attention/entropy_per_head':'explain/attention_entropy_per_head','moe/utilization_entropy':'explain/expert_utilization_entropy','moe/max_load_violation':'explain/max_load_violation','moe/dead_expert_count':'explain/dead_expert_count','moe/router_z_loss':'explain/router_z','logit_lens/ce':'explain/logit_lens_ce'}
            for source,target in aliases.items():
                if source in stats:stats[target]=stats[source]
            stats['explain/sae']={point:metrics for (point,index),metrics in self.hooks.metrics.items() if index==layer}
        nll,z=self.losses(self.norm(x).flatten(0,1),labels.flatten());n=valid.sum()""")
p.write_text(s,encoding='utf8')
