import copy
from contextlib import nullcontext
import importlib.util
import json
from pathlib import Path
import sys

import torch
import pytest

repo=Path(__file__).parents[1]/'g5-validation-only'
team=repo/'teams/05-architecture'
sys.path[:0]=[str(team/'harness'),str(team/'tests')]
from week2 import tst
from test_week2_model import fixture
from week2.model import LanguageModel
import test_week2_kas_v2 as kas

spec=importlib.util.spec_from_file_location('pr773_tst_candidate',Path(__file__).with_name('tst_candidate.py'))
candidate=importlib.util.module_from_spec(spec)
spec.loader.exec_module(candidate)
original=tst.tst_loss
torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32=False
results=[]

def check(model,label,device,bf16,training):
    model=model.to(device).train(training)
    other=copy.deepcopy(model)
    ids=torch.arange(48,device=device).reshape(2,24)%31
    targets=(ids+1)%31
    targets[0,-5:]=-100
    targets[1,0]=-100
    calls=[]
    hook=other.hidden_from_embeddings
    def recorded(x,valid):
        calls.append(1)
        return hook(x,valid)
    other.hidden_from_embeddings=recorded
    def amp():
        return torch.autocast('cuda',dtype=torch.bfloat16) if bf16 else nullcontext()
    cpu=torch.get_rng_state()
    cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    with amp():
        a=original(model,ids,targets,6)
    a.backward()
    after_cpu=torch.get_rng_state()
    after_cuda=torch.cuda.get_rng_state_all() if cuda is not None else None
    torch.set_rng_state(cpu)
    if cuda is not None:torch.cuda.set_rng_state_all(cuda)
    with amp():
        b=candidate.tst_loss(other,ids,targets,6)
    b.backward()
    assert torch.equal(a,b),(label,a,b)
    for (name,p),(other_name,q) in zip(model.named_parameters(),other.named_parameters()):
        assert name==other_name
        assert (p.grad is None)==(q.grad is None),name
        if p.grad is not None:assert torch.equal(p.grad,q.grad),(label,name)
    assert torch.equal(after_cpu,torch.get_rng_state())
    if cuda is not None:
        assert all(torch.equal(a,b) for a,b in zip(after_cuda,torch.cuda.get_rng_state_all()))
    assert len(calls)==1
    results.append({'case':label,'loss_gradients_rng_bit_identical':True,'hook_calls':len(calls)})

helper=kas.ModelIntegration()
try:
    for training in (True,False):
        cfg,rows,lengths=fixture()
        check(LanguageModel(cfg['model'],rows,lengths),f'dense-cpu-training={training}','cpu',False,training)
        _,_,_,model=helper.model()
        check(model,f'kas-cpu-training={training}','cpu',False,training)
        if torch.cuda.is_available():
            for bf16 in (False,True):
                _,_,_,model=helper.model()
                check(model,f'kas-cuda-bf16={bf16}-training={training}','cuda',bf16,training)
finally:
    helper.doCleanups()
Path(__file__).with_name('parity_results.json').write_text(json.dumps(results,indent=2))
print(json.dumps(results),flush=True)

# Redirect only this process to the proposed function before pytest imports its tests.
tst.tst_loss=candidate.tst_loss
raise SystemExit(pytest.main(['-q','-p','no:cacheprovider',
    str(team/'tests/test_week2_tst.py'),str(team/'tests/test_week2_tst_trainer.py'),
    str(team/'tests/test_week2_head_interface.py'),str(team/'tests/test_week2_kas_terms.py')]))
