import pathlib
p=pathlib.Path('outputs/team5-week1-audited-v3/teams/05-architecture/tests/test_frontier.py');s=p.read_text(encoding='utf8').replace('from model import MoE,Block,Attention,KE2Adapter,boundary_metadata','from model import MoE,Block,Attention,KE2Adapter,boundary_metadata,Model')
s=s.replace(' def test_wsd_coupled_to_anneal(self):', ''' def test_factorized_tied_output_formula_and_gradients(self):
  import types
  c=copy.deepcopy(C);c['tokenizer']['vocab_size']=8;c['output']['factorized_chunk_vocab']=3
  embedding=torch.nn.Embedding(8,6);obj=types.SimpleNamespace(c=c,head=None,embedding=embedding);x=torch.randn(2,6,requires_grad=True)
  actual=Model.project_logits(obj,x);expected=torch.nn.functional.linear(x,embedding.weight)
  torch.testing.assert_close(actual,expected)
  grads=torch.autograd.grad(actual.square().sum(),(x,embedding.weight),retain_graph=True);ref=torch.autograd.grad(expected.square().sum(),(x,embedding.weight));torch.testing.assert_close(grads[0],ref[0]);torch.testing.assert_close(grads[1],ref[1])
 def test_mup_attention_formula(self):
  c=copy.deepcopy(C);c['optimizer']['mup_enabled']=True;a=Attention(c);x=torch.randn(1,3,96);valid=torch.ones(1,3,dtype=torch.bool)
  q=a.rope(a.qnorm(a.q(x).view(1,3,3,32).transpose(1,2)));k=a.rope(a.knorm(a.k(x).view(1,3,1,32).transpose(1,2))).repeat_interleave(3,1);v=a.v(x).view(1,3,1,32).transpose(1,2).repeat_interleave(3,1)
  logits=(q@k.transpose(-1,-2))/32;prob=logits.masked_fill(~torch.ones(3,3,dtype=torch.bool).tril(),float('-inf')).softmax(-1);expected=a.out((prob@v).transpose(1,2).reshape(1,3,96));actual,_=a(x,valid,False);torch.testing.assert_close(actual,expected)
 def test_wsd_coupled_to_anneal(self):''')
p.write_text(s,encoding='utf8')
p=pathlib.Path('outputs/team5-week1-audited-v3/teams/05-architecture/tests/test_model_integration.py');s=p.read_text(encoding='utf8').replace(' def test_optimizer_roles(self):', ''' def test_four_roles_and_width_lr_hooks(self):
  import copy
  c=copy.deepcopy(self.c['optimizer']);c['mup_enabled']=True;c['mup_base_width']=48;c['router_lr_mult']=3.;c['ke2_lr_mult']=0.5
  opts,names=build_optimizers(self.model,c);self.assertEqual(set(names['roles']),{'dense_and_expert_2d','norms_and_biases_1d','moe_router_gate','ke2_kronecker_factors'})
  for opt in opts:
   for group in opt.param_groups:
    role=group['role']
    if role in ('norms_and_biases_1d','moe_router_gate'):self.assertEqual(group['weight_decay'],0.)
    if role=='moe_router_gate':self.assertEqual(group['lr_multiplier'],3.)
    if role=='ke2_kronecker_factors':self.assertEqual(group['lr_multiplier'],0.5)
    if role=='dense_and_expert_2d' and not group['parameter_name'].startswith('head.'):self.assertEqual(group['lr_multiplier'],0.5)
 def test_optimizer_roles(self):''');p.write_text(s,encoding='utf8')
