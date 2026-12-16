import copy
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import json
import numpy as np
import torch
from torch.nn import functional as F
TEAM=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(TEAM/"harness"))
from week2.model import KE2,codec,GQA,MoE,LanguageModel,SwiGLU
from week2.config import load,merge,validate,apply_arm
from train_week2 import apply_resolution

def fixture(head="untied_dense",mtp=False):
    c=merge(load(TEAM/"configs/week2/t1.yaml"),load(TEAM/"configs/week2/smoke_resolution.yaml"))
    c["optim"]["lr"]=1e-3;m=c["model"]
    m.update(vocab_size=31,n_embd=16,n_layer=2,n_head=4,n_kv_head=2,block_size=8,head_mode=head,tie_embeddings=head=="projected_ke2_tied",mtp=mtp,mtp_weight=1.0 if mtp else 0.0,head_weight_chunk_size=8)
    m["moe"].update(num_experts=4,top_k=2,num_shared=1,ffn_hidden=24)
    rng=np.random.default_rng(7)
    rows=rng.integers(0,256,(31,4),dtype=np.uint8);lengths=rng.integers(1,5,31,dtype=np.int16)
    return c,rows,lengths

class CodecTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(1234);self.c,self.rows,self.lengths=fixture()
    def test_sparse_projection_against_independent_f64_reference(self):
        layer=KE2(self.rows,self.lengths,16)
        ids=torch.arange(31);reference=[]
        for row,length in zip(self.rows,self.lengths):
            a=np.zeros(1024,dtype=np.float64)
            for p in range(int(length)):a[int(row[p])*4+p]=1/math.sqrt(int(length))
            a=(a-a.mean())/(a.std(ddof=1)+1e-6);reference.append(a)
        expected=torch.tensor(np.array(reference),dtype=torch.float32)@layer.projection.weight.t()
        actual=layer.projected(ids)
        torch.testing.assert_close(actual,expected,rtol=2e-5,atol=3e-6)
    def test_projection_gradients_match_dense(self):
        a=KE2(self.rows,self.lengths,16);b=copy.deepcopy(a);ids=torch.arange(31)
        weights=torch.randn(31,16)
        (a.projected(ids)*weights).sum().backward()
        dense=codec(torch.tensor(self.rows),torch.tensor(self.lengths))
        ((dense@b.projection.weight.t())*weights).sum().backward()
        torch.testing.assert_close(a.projection.weight.grad,b.projection.weight.grad,rtol=3e-5,atol=3e-5)
    def test_tied_head_has_no_independent_weight_and_refreshes(self):
        m=LanguageModel(self.c["model"]|{"head_mode":"projected_ke2_tied"},self.rows,self.lengths)
        self.assertIsNone(m.head)
        before=m.embedding.vocabulary_weight().detach().clone()
        with torch.no_grad():m.embedding.projection.weight.add_(torch.randn_like(m.embedding.projection.weight)*0.01)
        self.assertFalse(torch.equal(before,m.embedding.vocabulary_weight()))
    def test_checkpointed_tied_weight_gradient(self):
        layer=KE2(self.rows,self.lengths,16);layer.train()
        layer.vocabulary_weight(8).square().sum().backward()
        self.assertTrue(torch.isfinite(layer.projection.weight.grad).all())

class BackboneTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(1234);self.c,self.rows,self.lengths=fixture()
    def test_attention_causality(self):
        a=GQA(self.c["model"]);x=torch.randn(2,8,16);y=x.clone();y[:,4:]+=100
        torch.testing.assert_close(a(x)[:,:4],a(y)[:,:4],rtol=0,atol=0)
    def test_rope_preserves_pair_norm(self):
        a=GQA(self.c["model"]);x=torch.randn(2,4,8,4)
        torch.testing.assert_close(a.rotary(x).square().sum(-1),x.square().sum(-1),rtol=2e-6,atol=2e-6)
    def test_gqa_matches_per_head_attention_reference(self):
        a=GQA(self.c["model"]);x=torch.randn(2,8,16)
        q=a.rotary(a.q(x).reshape(2,8,4,4).transpose(1,2))
        k=a.rotary(a.k(x).reshape(2,8,2,4).transpose(1,2))
        v=a.v(x).reshape(2,8,2,4).transpose(1,2)
        heads=[]
        for head in range(4):
            scores=q[:,head]@k[:,head//2].transpose(-2,-1)/2
            scores=scores.masked_fill(~torch.ones(8,8,dtype=torch.bool).tril(),float("-inf"))
            heads.append(scores.softmax(-1)@v[:,head//2])
        expected=a.o(torch.stack(heads,dim=2).reshape(2,8,16))
        torch.testing.assert_close(a(x),expected)
    def test_swiglu_branch_widths(self):
        s=SwiGLU(16,24)
        self.assertEqual(tuple(s.gate.weight.shape),(24,16));self.assertEqual(tuple(s.up.weight.shape),(24,16))
        self.assertEqual(tuple(s.down.weight.shape),(16,24));self.assertIsNone(s.up.bias)
    def test_dispatch_outputs_and_gradients_match_dense_reference(self):
        a=MoE(self.c["model"]);b=copy.deepcopy(a);x=torch.randn(2,8,16,requires_grad=True);y=x.detach().clone().requires_grad_()
        valid=torch.ones(2,8,dtype=torch.bool);valid[:,-2:]=False
        actual=a(x,valid)
        flat=y.reshape(-1,16);scores=b.router(flat).softmax(-1);weights,choice=scores.topk(2,dim=-1);weights=weights/weights.sum(-1,keepdim=True)
        ref=torch.zeros_like(flat)
        for i,e in enumerate(b.experts):ref=ref+e(flat)*((choice==i)*weights).sum(-1,keepdim=True)
        for e in b.shared:ref=ref+e(flat)
        ref=(ref*valid.reshape(-1,1)).reshape(2,8,16)
        torch.testing.assert_close(actual,ref,rtol=2e-5,atol=1e-6)
        actual.square().sum().backward();ref.square().sum().backward()
        torch.testing.assert_close(x.grad,y.grad,rtol=3e-5,atol=1e-6)
        for p,q in zip(a.parameters(),b.parameters()):
            if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,rtol=3e-5,atol=2e-6)
    def test_forward_backward_repeatability_both_heads(self):
        for head in ["untied_dense","projected_ke2_tied"]:
            c,rows,lengths=fixture(head);traces=[]
            for _ in range(2):
                torch.manual_seed(1234);m=LanguageModel(c["model"],rows,lengths);opt=torch.optim.AdamW(m.parameters(),lr=1e-3)
                ids=torch.arange(16).reshape(2,8)%31;values=[]
                for _ in range(3):
                    opt.zero_grad();loss=F.cross_entropy(m(ids,torch.ones_like(ids,dtype=torch.bool)).reshape(-1,31),(ids+1).reshape(-1)%31)
                    loss.backward();opt.step();values.append(float(loss).hex())
                traces.append(values)
            self.assertEqual(*traces)
    def test_mtp_head_initialized_once(self):
        c,rows,lengths=fixture(head="projected_ke2_tied",mtp=True)
        linear=torch.nn.Linear
        with patch("week2.model.nn.Linear",side_effect=linear) as constructor:
            model=LanguageModel(c["model"],rows,lengths)
        calls=[call for call in constructor.call_args_list if call.args[:2]==(16,31)]
        self.assertEqual(len(calls),1,"MTP must not allocate/discard a duplicate head or consume extra RNG")
        self.assertIsNotNone(model.mtp_head)

    def test_mtp_is_explicit_and_gets_gradients(self):
        c,rows,lengths=fixture(mtp=True);m=LanguageModel(c["model"],rows,lengths)
        ids=torch.arange(8).reshape(1,8);n,t=m(ids,torch.ones_like(ids,dtype=torch.bool),return_mtp=True)
        (n.square().mean()+t.square().mean()).backward();self.assertIsNotNone(m.mtp_head.weight.grad)

class ConfigTests(unittest.TestCase):
    def test_open_choice_metadata_matches_current_schema(self):
        metadata=json.loads((TEAM/"configs/week2/open_choices.json").read_text())
        config=load(TEAM/"configs/week2/t1.yaml")
        for path in metadata:
            node=config
            for component in path.split("."):
                self.assertIn(component,node,path)
                node=node[component]
        self.assertEqual(metadata["evaluation.boundary_policy"]["supported"],[config["evaluation"]["boundary_policy"]])
        self.assertEqual(metadata["model.moe.bias"]["supported"],[False])

    def test_all_profiles_resolve_to_tied_baseline(self):
        smoke=load(TEAM/"configs/week2/smoke_resolution.yaml")
        for name in ["t1","t2","t3"]:
            c=load(TEAM/f"configs/week2/{name}.yaml")
            self.assertIs(c["model"]["tie_embeddings"],True)
            c=merge(c,smoke);c["optim"]["lr"]=1e-3
            self.assertEqual(c["model"]["head_mode"],"projected_ke2_tied")
            self.assertEqual(validate(c),[])
    def test_untied_baseline_rejected(self):
        c,_,_=fixture(head="untied_dense")
        self.assertTrue(any("baseline requires tied" in e for e in validate(c)))
    def test_exp5_untied_is_explicit_t2_exception(self):
        c=merge(load(TEAM/"configs/week2/t2.yaml"),load(TEAM/"configs/week2/smoke_resolution.yaml"))
        c["optim"]["lr"]=1e-3;c["intended"]["experiment"]="EXP-5"
        c["model"].update(head_mode="untied_dense",tie_embeddings=False)
        self.assertEqual(validate(c),[])
        c["intended"]["profile"]="T1"
        self.assertTrue(any("baseline requires tied" in e for e in validate(c)))

    def test_unresolved_baseline_rejected(self):
        c=load(TEAM/"configs/week2/t1.yaml");self.assertTrue(validate(c))
    def test_lead_lr_arm_translation(self):
        c=load(TEAM/"configs/week2/t1.yaml")
        c=apply_arm(c,TEAM/"configs/arms/exp1/lr_3e-3.yaml")
        self.assertEqual(c["optim"]["lr"],0.003);self.assertEqual(c["model"]["moe"]["ffn_hidden"],512)
    def test_lead_expert_override_preserves_shared_topk(self):
        c=apply_arm(load(TEAM/"configs/week2/t2.yaml"),TEAM/"configs/arms/exp3_experts_32.yaml")
        self.assertEqual((c["model"]["moe"]["num_experts"],c["model"]["moe"]["num_shared"],c["model"]["moe"]["top_k"],c["model"]["moe"]["ffn_hidden"]),(32,1,2,768))
    def test_resolution_cannot_change_sizes(self):
        with self.assertRaises(ValueError):apply_resolution(load(TEAM/"configs/week2/t1.yaml"),{"model":{"n_embd":128}})
    def test_muon_not_silently_adamw(self):
        c,_,_=fixture();c["optim"]["name"]="muon";self.assertTrue(any("Muon" in e for e in validate(c)))
    def test_absolute_widths_and_geometry(self):
        for name,w,l,h,kv,e,ffn,ctx,_ in [(n,*v) for n,v in __import__("week2.config",fromlist=["PROFILES"]).PROFILES.items()]:
            c=load(TEAM/f"configs/week2/{name.lower()}.yaml");m=c["model"]
            self.assertEqual((m["n_embd"],m["n_layer"],m["n_head"],m["n_kv_head"],m["moe"]["num_experts"],m["moe"]["ffn_hidden"],m["block_size"]),(w,l,h,kv,e,ffn,ctx))

if __name__=="__main__":unittest.main()
