"""Correctness-only tests. No optimizer steps or training loops."""
import argparse,array,copy,gzip,json,pathlib,sys,tempfile,unittest,os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'harness'))
from common import read_config,exact_byte_buffers,parameter_estimate
from data import Windows,batch_indices
import numpy as np
import torch
from model import Model,Top1MoE,Attention

class Correctness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1);torch.manual_seed(42);torch.use_deterministic_algorithms(True)
        cls.config=read_config(ROOT/'configs/tiny_v0.yaml')
    def test_exact_bytes_keep_partial_utf8(self):
        from tokenizers import Tokenizer
        bb,ll=exact_byte_buffers(TOKENIZER);tok=Tokenizer.from_file(TOKENIZER)
        mismatch=0
        artifact=json.loads(pathlib.Path(TOKENIZER).read_text(encoding='utf-8'));special={x['id'] for x in artifact['added_tokens'] if x['special']}
        for i in range(131072):
            if i not in special:
                mismatch+=bytes(bb[i*32:i*32+ll[i]])!=tok.decode([i],skip_special_tokens=False).encode()
        self.assertEqual(mismatch,1306);self.assertEqual(max(ll),32)
    def test_rank_sampling_same_effective_batch(self):
        expected=None
        for world in [1,2,4]:
            result=[]
            for micro in range(8//world):
                for rank in range(world):result+=batch_indices(3,micro,rank,world,8,1,101,42)
            self.assertEqual(len(set(result)),8)
            if expected is None:expected=result
            else:self.assertEqual(result,expected)
    def test_windows_never_cross_documents(self):
        with tempfile.TemporaryDirectory() as td:
            p=pathlib.Path(td);ids=array.array('I',[11,12,36,21,22,23,36])
            if sys.byteorder!='little':ids.byteswap()
            (p/'train.tokens.uint32.bin').write_bytes(ids.tobytes())
            with gzip.open(p/'train.jsonl.gz','wt',encoding='utf-8') as f:
                for offset,n in [(0,3),(3,4)]:f.write(json.dumps(dict(token_offset=offset,stored_tokens=n))+'\n')
            windows=Windows(p,'train',2);x,y=windows.batch(range(len(windows.windows)))
            self.assertEqual(x.tolist(),[[11,12],[21,22],[23,130726]])
            self.assertEqual(y.tolist(),[[12,36],[22,23],[36,-100]])
            windows.close()
    def test_attention_is_causal(self):
        a=Attention(self.config['model']);x=torch.randn(1,6,96);changed=x.clone();changed[:,3:]+=10
        torch.testing.assert_close(a(x)[:,:3],a(changed)[:,:3],atol=1e-6,rtol=1e-6)
    def test_sparse_experts_match_slow_reference_and_gradients(self):
        moe=Top1MoE(self.config['model']);reference=copy.deepcopy(moe)
        x=torch.randn(1,7,96,requires_grad=True);xr=x.detach().clone().requires_grad_(True);valid=torch.tensor([[True]*5+[False]*2])
        actual,aux,counts=moe(x,valid);flat=xr.reshape(-1,96);prob=reference.router(flat).softmax(-1);chosen=prob.argmax(-1)
        pieces=[]
        for i in range(7):pieces.append(reference.experts[int(chosen[i])](flat[i:i+1])*prob[i,chosen[i]] if valid[0,i] else flat[i:i+1]*0)
        expected=torch.cat(pieces).view_as(xr)
        torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-6)
        actual.square().sum().backward();expected.square().sum().backward()
        torch.testing.assert_close(x.grad,xr.grad,atol=1e-6,rtol=1e-6)
        for (name,p),(_,pr) in zip(moe.named_parameters(),reference.named_parameters()):
            self.assertIsNotNone(p.grad)
            torch.testing.assert_close(p.grad,pr.grad if pr.grad is not None else torch.zeros_like(p),atol=1e-5,rtol=1e-5)
        self.assertEqual(counts.sum().item(),5);self.assertTrue(torch.isfinite(aux))
        with self.assertRaises(AssertionError):torch.testing.assert_close(actual+1,expected,atol=1e-6,rtol=1e-6)
    def test_unused_experts_get_shaped_zero_gradients(self):
        for device in (['cpu','cuda'] if torch.cuda.is_available() else ['cpu']):
            moe=Top1MoE(self.config['model']).to(device)
            with torch.no_grad():moe.router.weight.zero_()  # all tokens select expert 0
            x=torch.randn(1,4,96,device=device,requires_grad=True)
            output,aux,counts=moe(x,torch.ones(1,4,device=device,dtype=torch.bool))
            (output.square().sum()+0.01*aux).backward()
            self.assertEqual(counts.long().tolist(),[4]+[0]*(self.config['model']['experts']-1))
            for expert in moe.experts[1:]:
                for p in expert.parameters():
                    self.assertIsNotNone(p.grad)
                    self.assertEqual(p.grad.shape,p.shape)
                    self.assertEqual(torch.count_nonzero(p.grad).item(),0)

    def test_kronecker_dynamic_reference_output_and_gradients(self):
        from kronecker_embeddings import KroneckerEmbedding
        bb,ll=exact_byte_buffers(TOKENIZER);lengths=array.array('h',ll)
        dynamic=KroneckerEmbedding(131072,8,pos_dim=32,mode='dynamic',byte_buffer=torch.frombuffer(bb,dtype=torch.uint8).reshape(131072,32),length_buffer=torch.frombuffer(lengths,dtype=torch.int16))
        from kronecker_embeddings.codec import kronecker_codec
        ids=torch.tensor([[36,66526,2420,13092]])
        actual=dynamic(ids)
        dense=kronecker_codec(dynamic._byte_buffer[ids.flatten()],dynamic._length_buffer[ids.flatten()],pos_dim=32).reshape(1,4,8192)
        expected=torch.nn.functional.linear(dense,dynamic.projection.weight)
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)
        g1=torch.autograd.grad(actual.square().sum(),dynamic.projection.weight,retain_graph=True)[0]
        g2=torch.autograd.grad(expected.square().sum(),dynamic.projection.weight)[0]
        torch.testing.assert_close(g1,g2,atol=0,rtol=0)
    def test_model_parameter_count_and_repeat_forward(self):
        model=Model(self.config,TOKENIZER).eval();self.assertEqual(sum(p.numel() for p in model.parameters()),parameter_estimate(self.config)['total'])
        self.assertFalse(any(isinstance(m,torch.nn.Embedding) for m in model.modules()))
        x=torch.tensor([[66526,2420,13092,732]]);y=torch.tensor([[2420,13092,732,36]])
        with torch.no_grad():a=model(x,y)[0];b=model(x,y)[0]
        torch.testing.assert_close(a,b,atol=0,rtol=0);self.assertTrue(torch.isfinite(a))
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_cuda_model_forward_backward_without_update(self):
        torch.cuda.manual_seed_all(42);model=Model(self.config,TOKENIZER).cuda()
        x=torch.tensor([[66526,2420,13092,732]],device='cuda');y=torch.tensor([[2420,13092,732,36]],device='cuda')
        a,aux,_=model(x,y);b,_,_=model(x,y)
        torch.testing.assert_close(a,b,atol=0,rtol=0)
        (a+aux*0.01).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--tokenizer',required=True);args=parser.parse_args();TOKENIZER=args.tokenizer
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Correctness))
    report=dict(status='PASS' if result.wasSuccessful() else 'FAIL',tests_run=result.testsRun,skipped=len(result.skipped),failures=len(result.failures),errors=len(result.errors),torch_version=str(torch.__version__),cuda_available=torch.cuda.is_available(),gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,scope='Correctness only; forward/backward with NO optimizer updates. Correctness tests do not perform optimizer updates; seed-1234 training evidence is recorded separately.')
    report_path=ROOT/'experiments/evidence/latest_model_correctness.json'
    report_path.parent.mkdir(parents=True,exist_ok=True)
    report_path.write_text(json.dumps(report,indent=2),encoding='utf-8');sys.exit(0 if result.wasSuccessful() else 1)
