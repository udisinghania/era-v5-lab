"""Correctness checks for features introduced in this research sandbox."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import copy,json,pathlib,sys,unittest
R=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'harness'))
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel,SDPBackend
from check_config import load_config,audit,pairs_unique
from model import Model,MoE,Attention,ReversibleBlock,ReversibleStack,parameter_groups,lr_at,RMSNorm
TOKENIZER=os.environ.get('TEAM5_TOKENIZER','D:/github_repos/BrahmicTokenizer-131K/tokenizer.json')
MEASURE={}
class Checks(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  torch.set_num_threads(1);torch.manual_seed(1234);torch.use_deterministic_algorithms(True)
  cls.c=load_config(R/'configs/config.json')
 def test_configs_and_source_registry(self):
  for p in (R/'configs').glob('*.json'):load_config(p)
 def test_checker_rejects_missing_source_null_and_unknown(self):
  d=json.loads((R/'configs/config.json').read_text())
  for mutate in [lambda x:x['model']['heads'].pop('source'),lambda x:x['model']['heads'].update(default=None),lambda x:x['model'].update(pretend_feature={'default':True,'source':{'ids':['TEAM5'],'reason':'bad'}}),lambda x:x['model']['heads']['source'].update(ids=['UNKNOWN'])]:
   bad=copy.deepcopy(d);mutate(bad);self.assertTrue(audit(bad)[1])
  with self.assertRaises(ValueError):json.loads('{"a":1,"a":2}',object_pairs_hook=pairs_unique)
 def test_checker_rejects_unsupported_combinations(self):
  d=json.loads((R/'configs/config.json').read_text())
  for key,val in [('kv_heads',2),('top_k',5),('latent_dim',96),('attention_dropout',0.1),('hidden_size',True)]:
   bad=copy.deepcopy(d);bad['model'][key]['default']=val;self.assertTrue(audit(bad)[1])
 def test_attention_causality_cpu_and_cuda(self):
  for dev in ['cpu']+(['cuda'] if torch.cuda.is_available() else []):
   a=Attention(self.c['model']).to(dev);x=torch.randn(1,7,96,device=dev);changed=x.clone();changed[:,4:]+=10
   torch.testing.assert_close(a(x)[:,:4],a(changed)[:,:4],rtol=1e-5,atol=1e-6)
 def test_reversible_inverse_and_broken_inverse_sentinel(self):
  b=ReversibleBlock(self.c['model']).double();x1=torch.randn(1,5,96,dtype=torch.double);x2=torch.randn_like(x1);mask=torch.ones(1,5,dtype=torch.bool)
  y1,y2,_,_=b(x1,x2,mask);a,z=b.inverse(y1,y2,mask)
  torch.testing.assert_close(a,x1,atol=1e-12,rtol=1e-12);torch.testing.assert_close(z,x2,atol=1e-12,rtol=1e-12)
  with self.assertRaises(AssertionError):torch.testing.assert_close(y1+b.f(z),x1,atol=1e-12,rtol=1e-12)
 def test_reconstruction_gradients_match_stored_autograd(self):
  for device,dtype,tol in [('cpu',torch.float64,1e-9)]+([('cuda',torch.float32,2e-5)] if torch.cuda.is_available() else []):
   m=copy.deepcopy(self.c['model']);m['layers']=3;a=ReversibleStack(m).to(device=device,dtype=dtype);b=copy.deepcopy(a);b.mode='autograd'
   x=torch.randn(1,5,96,device=device,dtype=dtype,requires_grad=True);xr=x.detach().clone().requires_grad_(True);mask=torch.tensor([[1,1,1,0,0]],device=device,dtype=torch.bool)
   ya,aa,ra=a(x,mask);yb,ab,rb=b(xr,mask)
   torch.testing.assert_close(ya,yb,atol=0,rtol=0);torch.testing.assert_close(ra,rb,atol=0,rtol=0)
   (ya.square().mean()+0.03*aa).backward();(yb.square().mean()+0.03*ab).backward()
   torch.testing.assert_close(x.grad,xr.grad,atol=tol,rtol=tol)
   maxerr=0.
   for (name,p),(_,q) in zip(a.named_parameters(),b.named_parameters()):
    self.assertIsNotNone(p.grad);torch.testing.assert_close(p.grad,q.grad,atol=tol,rtol=tol,msg=name);maxerr=max(maxerr,(p.grad-q.grad).abs().max().item())
   MEASURE[device+'_reconstruction_gradient_max_abs_error']=maxerr
 def test_reversible_saves_fewer_activation_elements(self):
  m=copy.deepcopy(self.c['model']);m['layers']=4;a=ReversibleStack(m);b=copy.deepcopy(a);b.mode='autograd';x=torch.randn(1,8,96,requires_grad=True);valid=torch.ones(1,8,dtype=torch.bool)
  def saved(model):
   sizes=[]
   with torch.autograd.graph.saved_tensors_hooks(lambda t:(sizes.append(t.numel()) or t),lambda t:t):model(x,valid)
   return sum(sizes)
  re,au=saved(a),saved(b);self.assertLess(re,au);MEASURE['stack_saved_tensor_elements_including_parameter_references']=dict(reconstruct=re,autograd=au)
 def test_latent_moe_slow_reference_outputs_and_gradients(self):
  a=MoE(self.c['model']).double();b=copy.deepcopy(a);x=torch.randn(1,6,96,dtype=torch.double,requires_grad=True);xx=x.detach().clone().requires_grad_(True);valid=torch.tensor([[1,1,1,1,0,0]],dtype=torch.bool)
  actual,aux,counts=a(x,valid);flat=xx.reshape(-1,96);p=b.router(flat).softmax(-1);chosen=torch.argsort(p,dim=-1,descending=True,stable=True)[:,:2];z=b.down(flat);rows=[]
  for i in range(6):
   if valid[0,i]:
    routed=sum(b.experts[int(j)](z[i:i+1])*p[i,int(j)] for j in chosen[i]);out=b.up(routed)
    for e in b.shared:out=out+e(flat[i:i+1])
   else:out=flat[i:i+1]*0
   rows.append(out)
  expected=torch.cat(rows).view_as(xx);torch.testing.assert_close(actual,expected,atol=1e-12,rtol=1e-12)
  actual.square().sum().backward();expected.square().sum().backward();torch.testing.assert_close(x.grad,xx.grad,atol=1e-10,rtol=1e-10)
  for (name,p),(_,q) in zip(a.named_parameters(),b.named_parameters()):torch.testing.assert_close(p.grad,q.grad if q.grad is not None else torch.zeros_like(p),atol=1e-10,rtol=1e-10,msg=name)
  self.assertEqual(counts.sum().item(),8);self.assertTrue(torch.isfinite(aux))
 def test_router_and_aux_finite_difference(self):
  a=MoE(self.c['model']).double();x=torch.randn(1,3,96,dtype=torch.double,requires_grad=True);valid=torch.ones(1,3,dtype=torch.bool)
  def objective():
   y,aux,_=a(x,valid);return y.square().sum()+0.03*aux
  objective().backward();p=a.router.weight;idx=(0,0);analytic=p.grad[idx].item();eps=1e-6
  with torch.no_grad():
   old=p[idx].item();p[idx]=old+eps;hi=objective().item();p[idx]=old-eps;lo=objective().item();p[idx]=old
  self.assertAlmostEqual(analytic,(hi-lo)/(2*eps),places=7)
 def test_norms_excluded_and_wsd_boundaries(self):
  # Full model construction also proves we do not allocate a learned token embedding.
  model=Model(self.c,TOKENIZER);self.assertFalse(any(isinstance(x,torch.nn.Embedding) for x in model.modules()));groups,names=parameter_groups(model,0.01)
  excluded={id(p) for p in groups[1]['params']}
  for mod in model.modules():
   if isinstance(mod,RMSNorm):self.assertIn(id(mod.weight),excluded)
  self.assertEqual(len(groups[0]['params'])+len(groups[1]['params']),len(list(model.parameters())))
  t=self.c['training'];self.assertAlmostEqual(lr_at(t,0),0.00006);self.assertAlmostEqual(lr_at(t,4),0.0003);self.assertAlmostEqual(lr_at(t,39),0.0003);self.assertAlmostEqual(lr_at(t,49),0.00003)
 def test_chunked_ce_matches_dense_loss_and_gradients(self):
  a=Model(self.c,TOKENIZER);b=copy.deepcopy(a);x=torch.randn(1,3,96);y=torch.tensor([[36,100,-100]])
  # Bypass stack to test head chunking independently, including ignored target.
  xa=x.clone().requires_grad_(True);xb=x.clone().requires_grad_(True)
  actual=sum(a.chunk_loss(xa.reshape(-1,96)[i:i+1],y.reshape(-1)[i:i+1]) for i in range(3));expected=F.cross_entropy(b.head(xb).reshape(-1,131072),y.reshape(-1),ignore_index=-100,reduction='sum')
  torch.testing.assert_close(actual,expected,atol=2e-6,rtol=1e-6);actual.backward();expected.backward();torch.testing.assert_close(xa.grad,xb.grad,atol=1e-6,rtol=1e-5);torch.testing.assert_close(a.head.weight.grad,b.head.weight.grad,atol=1e-6,rtol=1e-5)
 def test_cuda_full_model_all_parameters_get_finite_gradients(self):
  if not torch.cuda.is_available():self.skipTest('CUDA unavailable')
  a=Model(self.c,TOKENIZER).cuda();x=torch.tensor([[66526,2420,13092,732]],device='cuda');y=torch.tensor([[2420,13092,732,36]],device='cuda');ntp,aux,counts=a(x,y);(ntp/4+0.01*aux).backward()
  self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in a.parameters()));self.assertEqual(counts.sum().item(),16)

if __name__=='__main__':
 with sdpa_kernel([SDPBackend.MATH]):result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Checks))
 report=dict(status='PASS' if result.wasSuccessful() else 'FAIL',tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),measurements=MEASURE,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
 (R/'reports/correctness.json').write_text(json.dumps(report,indent=2));sys.exit(0 if result.wasSuccessful() else 1)
