import pathlib
r=pathlib.Path('outputs/team5-week1-audited-v2/teams/05-architecture')
p=r/'tests/test_model_integration.py';s=p.read_text(encoding='utf8').replace("self.assertIn('residual/input_output_cosine',b[-1][0])", "self.assertIn('residual/input_output_cosine',b[-1][0]);self.assertAlmostEqual(b[-1][-1]['explain/logit_lens_kl'],0.,places=6)")
s=s.replace(' def test_optimizer_roles(self):', ''' def test_native_probe_leaves_parameter_gradients_identical(self):
  m=self.model;m.train();x=torch.tensor([[130725,10,20]]);y=torch.tensor([[10,20,30]])
  m.zero_grad(set_to_none=True);a=m(x,y,False,False);(a[0]/a[1]+0.01*a[2]+0.001*a[3]).backward();expected={name:p.grad.clone() for name,p in m.named_parameters()}
  m.zero_grad(set_to_none=True);m.c['explainability']['sae_probe']['enabled']=True
  try:
   b=m(x,y,True,True);(b[0]/b[1]+0.01*b[2]+0.001*b[3]).backward()
   for name,p in m.named_parameters():torch.testing.assert_close(p.grad,expected[name],rtol=0,atol=0)
  finally:m.c['explainability']['sae_probe']['enabled']=False
 def test_optimizer_roles(self):''')
p.write_text(s,encoding='utf8')
p=r/'tests/test_native_contracts.py';s=p.read_text(encoding='utf8').replace(' def test_curriculum_boundary(self):', ''' def test_zero3_runtime_refuses_silent_fallback(self):
  from unittest.mock import patch
  import train
  with tempfile.TemporaryDirectory() as tmp:
   override=pathlib.Path(tmp)/'tiny.yaml';override.write_text((ROOT/'configs/tiny_moe.yaml').read_text().replace('zero_stage: 0','zero_stage: 3'))
   with patch.object(sys,'argv',['train.py','--override',str(override),'--tokenizer','unused','--out',str(pathlib.Path(tmp)/'run')]):
    with self.assertRaisesRegex(ValueError,'ZeRO-3 is a validated architecture contract only'):train.main()
 def test_curriculum_boundary(self):''')
p.write_text(s,encoding='utf8')
