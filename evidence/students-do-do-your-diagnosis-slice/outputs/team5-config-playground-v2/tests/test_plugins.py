import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import copy,json,pathlib,sys,unittest
R=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'harness'))
import torch
from check_config import load_config,audit
from model import Model,MoE,ReversibleStack,StandardStack,lr_at
from optimizers import ReferenceMuon,build_optimizers
TOKENIZER='D:/github_repos/BrahmicTokenizer-131K/tokenizer.json'
class Checks(unittest.TestCase):
 @classmethod
 def setUpClass(cls):torch.set_num_threads(1);torch.manual_seed(1234);torch.use_deterministic_algorithms(True);cls.c=load_config(R/'configs/config.json')
 def test_all_presets_validate(self):
  for p in (R/'configs').glob('*.json'):load_config(p)
 def test_midpoint_rejected_not_silently_mapped_to_additive(self):
  d=json.loads((R/'configs/config.json').read_text());d['model']['residual_type']['default']='midpoint';self.assertTrue(audit(d)[1])
 def test_missing_sources_and_bad_optimizers_rejected(self):
  d=json.loads((R/'configs/config.json').read_text())
  for group,key,val in [('muon','momentum',1.5),('muon','ns_steps',0),('adamw','learning_rate',None)]:
   bad=copy.deepcopy(d);bad['optimizer'][group][key]['default']=val;self.assertTrue(audit(bad)[1])
  bad=copy.deepcopy(d);bad['optimizer']['muon']['learning_rate'].pop('source');self.assertTrue(audit(bad)[1])
 def test_muon_update_matches_independent_float64_polynomial_reference(self):
  for shape in [(12,8),(8,12)]:
   p=torch.nn.Parameter(torch.randn(shape));start=p.detach().double().clone();cfg=self.c['optimizer']['muon'];o=ReferenceMuon([p],cfg);buffer=torch.zeros_like(start)
   for _ in range(3):
    g=torch.randn(shape);p.grad=g.clone();buffer=cfg['momentum']*buffer+g.double();z=g.double()+cfg['momentum']*buffer
    flip=z.shape[0]>z.shape[1]
    if flip:z=z.transpose(0,1)
    z=z/(torch.linalg.vector_norm(z)+cfg['eps'])
    for __ in range(cfg['ns_steps']):
     gram=z.matmul(z.transpose(0,1));z=3.4445*z-4.775*gram.matmul(z)+2.0315*gram.matmul(gram.matmul(z))
    if flip:z=z.transpose(0,1)
    expected=start*(1-cfg['learning_rate']*cfg['weight_decay'])-cfg['learning_rate']*max(1,shape[0]/shape[1])**0.5*z
    o.step();torch.testing.assert_close(p.double(),expected,atol=1e-6,rtol=1e-5);start=expected
 def test_parameter_coverage_and_instructor_reservations(self):
  m=Model(self.c,TOKENIZER);opts,names=build_optimizers(m,self.c['optimizer']);self.assertEqual(names['optimizer_order'],['muon','adamw'])
  self.assertNotIn('embedding.projection.weight',names['muon']);self.assertNotIn('head.weight',names['muon']);self.assertIn('embedding.projection.weight',names['adamw_decay']);self.assertIn('head.weight',names['adamw_decay']);self.assertTrue(all('.norm.weight' in n or n=='norm.weight' for n in names['adamw_no_decay']))
  all_ids=[id(p) for o in opts for g in o.param_groups for p in g['params']];self.assertEqual(len(all_ids),len(set(all_ids)));self.assertEqual(len(all_ids),len(list(m.parameters())))
 def test_both_moe_spaces_and_both_residuals_have_finite_gradients(self):
  for moe in ['standard','latent']:
   for residual in ['standard','reversible']:
    m=copy.deepcopy(self.c['model']);m['moe_type']=moe;m['latent_dim']=48 if moe=='latent' else 96
    stack=StandardStack(m) if residual=='standard' else ReversibleStack(dict(m,reversible_backward='reconstruct'))
    x=torch.randn(1,4,96,requires_grad=True);valid=torch.tensor([[1,1,1,0]],dtype=torch.bool);y,aux,counts=stack(x,valid);(y.square().mean()+0.01*aux).backward();self.assertTrue(torch.isfinite(x.grad).all());self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in stack.parameters()));self.assertTrue(torch.all(counts.sum(-1)==6))
 def test_matched_ablation_uses_identical_initial_model(self):
  models=[]
  for cfg in ['config.json','normal_adamw.json']:
   torch.manual_seed(1234);models.append(Model(load_config(R/'configs'/cfg),TOKENIZER))
  for p,q in zip(models[0].parameters(),models[1].parameters()):torch.testing.assert_close(p,q,atol=0,rtol=0)
 def test_schedule_factor_applies_to_separate_peak_rates(self):
  t=self.c['training'];f0=lr_at(t,0)/t['schedule_base_learning_rate'];fend=lr_at(t,49)/t['schedule_base_learning_rate'];self.assertAlmostEqual(f0,0.2);self.assertAlmostEqual(fend,0.1)
if __name__=='__main__':
 from torch.nn.attention import sdpa_kernel,SDPBackend
 with sdpa_kernel([SDPBackend.MATH]):r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Checks))
 (R/'reports/correctness.json').write_text(json.dumps(dict(status='PASS' if r.wasSuccessful() else 'FAIL',tests=r.testsRun,errors=len(r.errors),failures=len(r.failures)),indent=2));sys.exit(0 if r.wasSuccessful() else 1)
