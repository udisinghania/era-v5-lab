import pathlib
r=pathlib.Path('outputs/team5-week1-audited-v3-attention/teams/05-architecture');p=r/'harness/model.py';s=p.read_text(encoding='utf8');start=s.index('class Attention(');end=s.index('class Expert(',start);s=s[:start]+pathlib.Path('work/universal_attention_class.txt').read_text()+ '\n'+s[end:]
s=s.replace('self.renorm=m[\'normalize_selected_weights\'];self.scale=m[\'output_scale\']',"self.renorm=m['norm_topk_prob'];self.scale=m['routed_scaling_factor']").replace("m['routed_intermediate_size']","m['moe_intermediate_size']")
s=s.replace("p=(logits/self.temperature).softmax(-1);selection=", "p=(logits/self.temperature).softmax(-1) if self.settings['scoring_func']=='softmax' else (logits/self.temperature).sigmoid();selection=")
s=s.replace("selected=selection.argsort(dim=-1,descending=True,stable=True)[...,:self.k]", """n_group=self.settings['n_group'];group_width=selection.shape[-1]//n_group
        if n_group>1:
            scores=selection.reshape(*selection.shape[:-1],n_group,group_width).amax(-1);groups=scores.argsort(dim=-1,descending=True,stable=True)[...,:self.settings['topk_group']]
            allowed=groups[...,None].eq(torch.arange(n_group,device=x.device)).any(-2).repeat_interleave(group_width,-1);selection=selection.masked_fill(~allowed,float('-inf'))
        selected=selection.argsort(dim=-1,descending=True,stable=True)[...,:self.k]""")
s=s.replace('def __init__(self,d,f):super().__init__();self.gate=', 'def __init__(self,d,f,activation_checkpointing=False):super().__init__();self.activation_checkpointing=activation_checkpointing;self.gate=')
s=s.replace('def forward(self,x):return self.down(F.silu(self.gate(x))*self.up(x))', "def forward(self,x):\n        def compute(value):return self.down(F.silu(self.gate(value))*self.up(value))\n        return checkpoint(compute,x,use_reentrant=False) if self.activation_checkpointing and torch.is_grad_enabled() else compute(x)")
s=s.replace("Expert(z,m['moe_intermediate_size'])", "Expert(z,m['moe_intermediate_size'],c['distributed']['activation_checkpointing'])").replace("Expert(d,m['shared_intermediate_size'])", "Expert(d,m['shared_intermediate_size'],c['distributed']['activation_checkpointing'])")
s=s.replace("self.attn=Attention(c);self.moe=DensePrefix(c) if layer<c['moe']['first_k_dense_replace'] else MoE(c)", "self.attn=Attention(c,layer);self.post_attn=RMSNorm(d,eps) if c['model']['norm_placement']=='peri_norm' else nn.Identity();self.post_mlp=RMSNorm(d,eps) if c['model']['norm_placement']=='peri_norm' else nn.Identity();self.moe=DensePrefix(c) if layer<c['moe']['first_k_dense_replace'] or (layer-c['moe']['first_k_dense_replace'])%c['moe']['moe_layer_freq'] else MoE(c)")
s=s.replace('document_ids=None):\n        before=x;', 'document_ids=None,kv_context=None):\n        before=x;')
s=s.replace('self.attn(self.n1(x),valid,telemetry,position_ids,document_ids);x=x+xatt','self.attn(self.n1(x),valid,telemetry,position_ids,document_ids,kv_context=kv_context);x=x+self.post_attn(xatt)')
s=s.replace('x=x+out;stats.update(routing)','x=x+self.post_mlp(out);stats.update(routing)')
s=s.replace("c['moe']['moe_intermediate_size'])", "c['model']['d_ff'],c['distributed']['activation_checkpointing'])")
s=s.replace('lens_states=[]','lens_states=[];kv_context={}')
s=s.replace('block(x,valid,telemetry,self.hooks,layer,position_ids,document_ids)','block(x,valid,telemetry,self.hooks,layer,position_ids,document_ids,kv_context)')
p.write_text(s,encoding='utf8')
