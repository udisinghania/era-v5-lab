import pathlib
p=pathlib.Path('outputs/team5-week1-audited-v3/teams/05-architecture/harness/model.py');s=p.read_text(encoding='utf8')
s=s.replace("self.theta=a['rope_theta']", "self.theta=a['rope_theta'];self.config=c;self.cap=a['attn_logit_softcapping']")
s=s.replace('def rope(self,x):','def rope(self,x,position_ids=None):').replace("angle=torch.arange(x.shape[-2],device=x.device)[:,None]*inv[None,:]", "positions=torch.arange(x.shape[-2],device=x.device)[None,:] if position_ids is None else position_ids\n        angle=positions[:,None,:,None]*inv[None,None,None,:]")
s=s.replace('def forward(self,x,valid,telemetry):','def forward(self,x,valid,telemetry,position_ids=None,document_ids=None):',1)
s=s.replace("q=self.qnorm(self.q(x).view(b,t,self.h,self.hd).transpose(1,2));k=self.knorm(self.k(x).view(b,t,self.kv,self.hd).transpose(1,2));v=", "q=self.q(x).view(b,t,self.h,self.hd).transpose(1,2);k=self.k(x).view(b,t,self.kv,self.hd).transpose(1,2)\n        if self.config['attention']['use_qk_norm']:q=self.qnorm(q);k=self.knorm(k)\n        v=")
s=s.replace('q=self.rope(q);k=self.rope(k)', 'q=self.rope(q,position_ids);k=self.rope(k,position_ids)')
s=s.replace("logits=q.float()@k.float().transpose(-1,-2)/math.sqrt(self.hd)", "denominator=self.hd if self.config['optimizer']['mup_enabled'] else math.sqrt(self.hd)\n        logits=q.float()@k.float().transpose(-1,-2)/denominator\n        if self.cap>0:logits=self.cap*torch.tanh(logits/self.cap)")
s=s.replace("        p=logits.masked_fill", "        if document_ids is not None:mask=mask & document_ids[:,None,:,None].eq(document_ids[:,None,None,:])\n        mask=mask | ((~valid)[:,None,:,None]&torch.eye(t,device=x.device,dtype=torch.bool)[None,None])\n        p=logits.masked_fill")
s=s.replace("stats={}\n        if telemetry:", "stats={}\n        if telemetry:stats['attn/qk_norm_scale']=float(q.detach().square().mean().sqrt())\n        if telemetry:",1)
s=s.replace("self.scale=m['output_scale'];self.router", "self.scale=m['output_scale'];self.settings=m;self.temperature=1.;self.router")
s=s.replace("        self.compress=", "        self.register_buffer('router_bias',torch.zeros(m['num_experts']));self.register_buffer('pending_counts',torch.zeros(m['num_experts']))\n        self.compress=",1)
s=s.replace("p=logits.softmax(-1);selected=p.argsort", "p=(logits/self.temperature).softmax(-1);selection=p+self.router_bias.detach() if self.settings['router_balance_mode'] in ('aux_loss_free_bias','hybrid') else p;selected=selection.argsort")
s=s.replace("        weights=p*chosen", "        requested=chosen.sum((0,1)).float()\n        if self.training:self.pending_counts.add_(requested.detach())\n        requests=chosen.clone()\n        if not self.settings['dropless_moe']:\n            capacity=math.ceil((self.settings['train_capacity_factor'] if self.training else self.settings['eval_capacity_factor'])*int(valid.sum())*self.k/len(self.experts))\n            flat=chosen.flatten(0,1);chosen=chosen & (flat.cumsum(0).reshape_as(chosen)<=capacity)\n        weights=p*chosen")
s=s.replace("        for expert in self.shared:out=out+expert(x)*valid[...,None]", "        routed_norm=out.detach().norm();shared_out=torch.zeros_like(out)\n        for expert in self.shared:shared_out=shared_out+expert(x)*valid[...,None]\n        out=out+shared_out")
s=s.replace("aux=len(self.experts)*(fraction*mean).sum();router_z", "aux=len(self.experts)*((requested/(n*self.k))*mean).sum()\n        if self.settings['router_balance_mode']=='aux_loss_free_bias':aux=aux*0\n        router_z")
s=s.replace("'moe/dropped_token_ratio':0.0", "'moe/dropped_token_ratio':float((valid & ~chosen.any(-1)).sum()/n),'moe/dropped_slot_ratio':float((requests.sum()-chosen.sum())/(n*self.k)),'moe/shared_expert_norm_ratio':float(shared_out.detach().norm()/(routed_norm+1e-12)),'moe/router_bias_max_abs':float(self.router_bias.abs().max())")
s=s.replace("return out,aux,router_z,stats\n\nclass Block", "return out,aux,router_z,stats\n    @torch.no_grad()\n    def finish_update(self):\n        if self.settings['router_balance_mode'] in ('aux_loss_free_bias','hybrid') and self.pending_counts.sum()>0:self.router_bias.add_(self.settings['bias_update_rate']*torch.sign(self.pending_counts.mean()-self.pending_counts))\n        self.pending_counts.zero_()\n\nclass Block")
s=s.replace('def __init__(self,c):super().__init__();d=c[\'model\'][\'hidden_size\'];eps=c[\'model\'][\'norm_eps\'];self.n1=RMSNorm(d,eps);self.n2=RMSNorm(d,eps);self.attn=Attention(c);self.moe=MoE(c)', "def __init__(self,c,layer=0):super().__init__();d=c['model']['hidden_size'];eps=c['model']['norm_eps'];self.n1=RMSNorm(d,eps);self.n2=RMSNorm(d,eps);self.attn=Attention(c);self.moe=DensePrefix(c) if layer<c['moe']['first_k_dense_replace'] else MoE(c)")
s=s.replace('def forward(self,x,valid,telemetry,hooks=None,layer=0):','def forward(self,x,valid,telemetry,hooks=None,layer=0,position_ids=None,document_ids=None):')
s=s.replace('self.attn(self.n1(x),valid,telemetry)', 'self.attn(self.n1(x),valid,telemetry,position_ids,document_ids)')
s=s.replace('def __init__(self,c,tokenizer):','def __init__(self,c,tokenizer,embedding_provider=None):',1)
s=s.replace("self.embedding=KroneckerEmbedding(v,d,", "base=embedding_provider or KroneckerEmbedding(v,c['embedding']['ke2']['output_dim'],")
s=s.replace("self.blocks=nn.ModuleList([Block(c) for _ in range(c['model']['num_layers'])])", "self.embedding=KE2Adapter(base,c['embedding']['ke2']['output_dim'],d,c)\n        self.blocks=nn.ModuleList([Block(c,i) for i in range(c['model']['num_layers'])])")
s=s.replace("self.head=nn.Linear(d,c['tokenizer']['padded_vocab_size'],bias=False)", "self.head=nn.Linear(d,c['tokenizer']['padded_vocab_size'],bias=False) if c['output']['projection_type']=='untied_dense' else None")
s=s.replace("if param.ndim==2 and name!='embedding.projection.weight':nn.init.normal_(param,std=0.02)", "if param.ndim==2 and not name.startswith('embedding.'):\n                scale=math.sqrt(c['optimizer']['mup_base_width']/param.shape[1]) if c['optimizer']['mup_enabled'] else 1.\n                nn.init.normal_(param,std=0.02*scale)")
s=s.replace('    def losses(self,x,y):', '''    @torch.no_grad()
    def finish_routing_update(self):
        for module in self.modules():
            if isinstance(module,MoE):module.finish_update()
    def project_logits(self,x):
        if self.head is not None:logits=self.head(x).float()
        else:
            pieces=[];v=self.c['tokenizer']['vocab_size'];chunk=self.c['output']['factorized_chunk_vocab']
            for start in range(0,v,chunk):
                ids=torch.arange(start,min(v,start+chunk),device=x.device)
                def project(h,token_ids):return F.linear(h,self.embedding(token_ids)).float()
                pieces.append(checkpoint(project,x,ids,use_reentrant=False) if torch.is_grad_enabled() else project(x,ids))
            logits=torch.cat(pieces,-1)
        opt=self.c['optimizer']
        if opt['mup_enabled']:logits=logits*opt['mup_output_mult']/(self.c['model']['hidden_size']/opt['mup_base_width'])
        cap=self.c['output']['final_logit_softcapping']
        return cap*torch.tanh(logits/cap) if cap>0 else logits
    def losses(self,x,y):''')
s=s.replace('self.head(h).float()', 'self.project_logits(h)').replace('self.head(final[start:start+chunk]).float()', 'self.project_logits(final[start:start+chunk])').replace('self.head(intermediate[start:start+chunk]).float()', 'self.project_logits(intermediate[start:start+chunk])')
s=s.replace('def forward(self,ids,labels,telemetry=False,lens=False):','def forward(self,ids,labels,telemetry=False,lens=False,position_ids=None,document_ids=None):')
s=s.replace("valid=labels.ne(-100);", "valid=labels.ne(-100)&ids.ne(self.c['tokenizer']['pad_id'])\n        labels=labels.masked_fill(~valid,-100)\n        if position_ids is None or document_ids is None:\n            positions,documents=boundary_metadata(ids,self.c['tokenizer']['eos_id'],self.c['tokenizer']['bos_id']);position_ids=positions if position_ids is None else position_ids;document_ids=documents if document_ids is None else document_ids\n        ")
s=s.replace('block(x,valid,telemetry,self.hooks,layer)', 'block(x,valid,telemetry,self.hooks,layer,position_ids,document_ids)')
s += '''\n\ndef boundary_metadata(ids,eos,bos):
    starts=ids.eq(bos);starts[:,0]=True
    starts[:,1:]=starts[:,1:] | ids[:,:-1].eq(eos)
    documents=starts.long().cumsum(-1);absolute=torch.arange(ids.shape[1],device=ids.device).expand_as(ids)
    latest=torch.where(starts,absolute,torch.zeros_like(absolute)).cummax(-1).values
    return absolute-latest,documents

class KE2Adapter(nn.Module):
    def __init__(self,base,input_dim,output_dim,c):
        super().__init__();self.base=base;self.settings=c['embedding'];self.eps=c['model']['norm_eps']
        if input_dim!=output_dim and self.settings['ke2_projection_adapter']!='linear_if_needed':raise ValueError('KE2 width mismatch needs projection adapter')
        self.projection=nn.Linear(input_dim,output_dim,bias=False) if input_dim!=output_dim else nn.Identity()
    def forward(self,ids):
        x=self.base(ids).float()
        if self.settings['ke2_variance_norm']:
            centered=x-x.mean(-1,keepdim=True);x=centered*torch.rsqrt(centered.square().mean(-1,keepdim=True)+self.eps)
        return self.projection(x)*self.settings['ke2_embed_scale']

class DensePrefix(nn.Module):
    def __init__(self,c):super().__init__();self.expert=Expert(c['model']['hidden_size'],c['moe']['routed_intermediate_size'])
    def forward(self,x,valid,hooks=None,layer=0):
        output=self.expert(x)*valid[...,None];zero=output.sum()*0
        return output,zero,zero,{'moe/dense_prefix':True,'moe/shared_expert_norm_ratio':0.,'moe/router_bias_max_abs':0.}
'''
# Avoid accidental recursion introduced by replacement inside project_logits.
s=s.replace('if self.head is not None:logits=self.project_logits(x)','if self.head is not None:logits=self.head(x).float()')
p.write_text(s,encoding='utf8')
