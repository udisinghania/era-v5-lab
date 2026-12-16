import copy
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
HARNESS=Path(os.environ.get('G5_HARNESS',ROOT/'work/growth-scientific-launcher/teams/05-architecture/harness'))
os.environ['G5_HARNESS']=str(HARNESS)
sys.path[:0]=[str(HARNESS),str(HARNESS.parent/'tests')]
import numpy as np
import torch
from week2.model import LanguageModel
from week2.kas_v2 import KASCodec
from week2.optim import build_optimizer,lr_scale,set_lr_scale
from week2.growth_optimizer import tree_sha256
from test_week2_model import fixture
from train_week2 import scored_ntp_loss
from tpu_support import (build_codes,attach_tables,static_loss,TpuOptimizer,cpu_tree,atomic_save,
                         strict_restore_model,validate_optimizer_state,file_sha)
from tpu_runtime import Runtime
from train_growth_tpu import strict_checkpoint,retention


def small():
    cfg,rows,lengths=fixture();cfg['model']['head_mode']='kas_v2'
    cfg['optim'].update(name='muon',muon_lr=.006,head_sgd=False,weight_decay=.01,schedule='wsd',
                        warmup_frac=.25,decay_frac=.25,final_lr_frac=0.)
    with patch('week2.kas_v2.initialize_prior',return_value={}):
        model=LanguageModel(cfg['model'],rows,lengths)
    return model,cfg,rows,lengths


class TpuPortTests(unittest.TestCase):
    def test_kas_tables_logits_and_gradients_match_reference(self):
        torch.manual_seed(12);a,cfg,rows,lengths=small();b=copy.deepcopy(a)
        with tempfile.TemporaryDirectory() as t:
            build_codes(rows,lengths,a.codec,t)
            codes=[torch.from_numpy(np.load(Path(t)/name)) for name in ['input.npy','head.npy']]
            attach_tables(b,*codes,torch.device('cpu'))
            self.assertEqual(set(a.state_dict()),set(b.state_dict()))
            self.assertEqual(b.codec.G.dtype,torch.float64)
            x=torch.randint(0,31,(2,8));y=torch.randint(0,31,(2,8));y[0,4:]=-100
            a.eval();b.eval()
            torch.testing.assert_close(a(x,y!=-100),b(x,y!=-100),rtol=3e-4,atol=4e-5)
            a.train();b.train();state=torch.get_rng_state()
            loss_a=scored_ntp_loss(a,x,y);loss_a.backward()
            torch.set_rng_state(state);loss_b=static_loss(b,x,y);loss_b.backward()
            torch.testing.assert_close(loss_a,loss_b,rtol=2e-5,atol=1e-4)
            for (name,pa),(_,pb) in zip(a.named_parameters(),b.named_parameters()):
                torch.testing.assert_close(pa.grad,pb.grad,rtol=8e-4,atol=4e-4,msg=name)
            build_codes(rows,lengths,a.codec,t) # verified reuse
            with (Path(t)/'head.npy').open('r+b') as f:f.seek(-1,2);f.write(b'X')
            with self.assertRaisesRegex(ValueError,'code table changed'):build_codes(rows,lengths,a.codec,t)

    def test_optimizers_match_native_and_skip_idle_momentum(self):
        torch.manual_seed(3);a,cfg,_,_=small();b=copy.deepcopy(a)
        native=build_optimizer(a,cfg['optim']);ported=TpuOptimizer(b,cfg['optim'],8)
        for step in range(1,9):
            native.zero_grad();ported.zero_grad()
            for (name,pa),(_,pb) in zip(a.named_parameters(),b.named_parameters()):
                # Router stays genuinely never initialized; another weight is
                # warm, then receives an exact zero gradient.
                if '.router.' in name:ga=torch.zeros_like(pa)
                elif step in (3,4) and pa.ndim==2:ga=torch.zeros_like(pa)
                else:ga=torch.randn_like(pa)*.1
                pa.grad=ga;pb.grad=ga.clone()
            set_lr_scale(native,lr_scale(step,8,cfg['optim']));native.step();ported.step()
            for (name,pa),(_,pb) in zip(a.named_parameters(),b.named_parameters()):
                torch.testing.assert_close(pa,pb,rtol=1e-4,atol=3e-6,msg=name)
        ns=native.state_dict();ps=ported.state_dict()
        for kind in ['muon','adamw']:
            self.assertEqual(set(ns[kind]['state']),set(ps[kind]['state']))
            for key in ns[kind]['state']:
                for slot in ns[kind]['state'][key]:
                    torch.testing.assert_close(ns[kind]['state'][key][slot],ps[kind]['state'][key][slot],rtol=1e-5,atol=2e-7)
        validate_optimizer_state(b,cfg['optim'],ps)

    def test_exact_cpu_resume_including_optimizer_schedule_and_rng(self):
        torch.manual_seed(7);random.seed(7);np.random.seed(7)
        model,cfg,_,_=small();optimizer=TpuOptimizer(model,cfg['optim'],8);runtime=Runtime('cpu-test')
        def advance(model,opt,start,end):
            trace=[]
            for _ in range(start,end):
                opt.zero_grad()
                for p in model.parameters():p.grad=torch.randn_like(p)*.1
                opt.step();trace.append(float(next(model.parameters()).sum()))
            return trace
        advance(model,optimizer,0,3)
        saved=dict(model=cpu_tree(model.state_dict()),optimizer=cpu_tree(optimizer.state_dict()),rng=runtime.rng())
        expected=advance(model,optimizer,3,8)
        other,_,_,_=small();strict_restore_model(other,saved['model'])
        opt2=TpuOptimizer(other,cfg['optim'],8,completed=3);opt2.load_state_dict(saved['optimizer']);runtime.restore_rng(saved['rng'])
        actual=advance(other,opt2,3,8)
        self.assertEqual(expected,actual)
        self.assertEqual(tree_sha256(model.state_dict()),tree_sha256(other.state_dict()))
        self.assertEqual(tree_sha256(optimizer.state_dict()),tree_sha256(opt2.state_dict()))

    def test_strict_model_and_populated_slot_rejection(self):
        model,cfg,_,_=small();state=cpu_tree(model.state_dict());state.pop('blocks.0.moe.router_bias')
        with self.assertRaises(ValueError):strict_restore_model(model,state)
        optimizer=TpuOptimizer(model,cfg['optim'],8)
        for p in model.parameters():p.grad=torch.ones_like(p)
        optimizer.step();state=cpu_tree(optimizer.state_dict())
        next(iter(state['muon']['state'].values())).pop('buf')
        # An absent entire state is legitimate only if the checkpoint hash says
        # it was saved that way. Partial populated state is always invalid.
        state['muon']['state'][next(iter(state['muon']['state']))]={'unexpected':torch.tensor(1.)}
        with self.assertRaises(ValueError):validate_optimizer_state(model,cfg['optim'],state)

    def test_checkpoint_corruption_and_retention(self):
        with tempfile.TemporaryDirectory() as t:
            folder=Path(t);manifest=dict(sha256='study')
            for step in range(3):
                target=folder/f'step-{step:08d}';target.mkdir()
                atomic_save(dict(study='study',stage='dense',world=1,step=step),target/'state.pt')
                (target/'COMMIT.json').write_text(json.dumps(dict(study='study',stage='dense',world=1,step=step,
                    files={'state.pt':file_sha(target/'state.pt')})))
            strict_checkpoint(target,manifest,'dense',1)
            retention(folder);self.assertFalse((folder/'step-00000000').exists())
            with (target/'state.pt').open('ab') as f:f.write(b'broken')
            with self.assertRaisesRegex(ValueError,'checksum'):strict_checkpoint(target,manifest,'dense',1)

    def test_global_token_weighted_replica_gradients(self):
        torch.manual_seed(15);a=torch.nn.Linear(4,7);b=copy.deepcopy(a)
        x=torch.randn(8,5,4);y=torch.randint(0,7,(8,5));y[0,1:]=-100;y[3,3:]=-100
        count=int((y!=-100).sum())
        full=torch.nn.functional.cross_entropy(a(x).reshape(-1,7),y.reshape(-1),reduction='sum')/count
        full.backward()
        summed=[torch.zeros_like(p) for p in b.parameters()]
        for rank in range(8):
            b.zero_grad();loss=torch.nn.functional.cross_entropy(b(x[rank]).reshape(-1,7),y[rank],reduction='sum')/count
            loss.backward()
            for total,p in zip(summed,b.parameters()):total.add_(p.grad)
        for total,p in zip(summed,a.parameters()):torch.testing.assert_close(total,p.grad,rtol=1e-5,atol=1e-7)


if __name__=='__main__':unittest.main()
