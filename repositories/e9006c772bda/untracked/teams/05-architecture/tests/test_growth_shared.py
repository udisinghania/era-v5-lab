"""Inherited shared channels: strict mapping, always-on execution, migration and recovery."""
import copy,json,tempfile
from pathlib import Path
from unittest.mock import patch
import pytest
import torch
from growth_recovery_fixture import prepare,model_for,optimizer_for,stream_for,progress,update,identity_for
from week2.model import LanguageModel
from week2.growth_shared import build_shared_growth,load_shared_growth
from week2.growth_optimizer import migrate_optimizer_state,optimizer_members,tree_sha256
from week2.growth_checkpoint import save_stage_checkpoint,load_stage_checkpoint,_capture_rng
from week2.growth_experts import build_expert_growth,load_expert_growth
from week2.growth_native import read_stage,convert_native_stage,file_sha256

def target_for(source):
    spec=copy.deepcopy(source.spec);spec['moe']['num_shared']=1
    with torch.random.fork_rng(devices=[]),patch('week2.kas_v2.initialize_prior',return_value={'test_only':True}):
        return LanguageModel(spec,source.embedding.rows.numpy(),source.embedding.lengths.numpy())

def setup_pair():
    torch.set_num_threads(1);torch.manual_seed(1234)
    src,opt,stream,state,lineage=prepare('upcycle')
    for _ in range(2):update(src,opt,stream,state,'upcycle')
    dst=target_for(src);weights,receipt=build_shared_growth(src,dst);load_shared_growth(src,dst,weights,receipt)
    newopt=optimizer_for(dst);migration=migrate_optimizer_state(src,dst,opt,newopt,receipt)
    return src,opt,dst,newopt,receipt,migration

def test_fixed_copy_and_mixed_channel_copy_preserve_all_other_roles():
    src,_,dst,_,receipt,_=setup_pair();before=tree_sha256(src.state_dict())
    for key,value in src.state_dict().items():assert torch.equal(value,dst.state_dict()[key])
    assert torch.equal(dst.blocks[0].moe.shared[0].gate.weight,src.blocks[0].moe.experts[0].gate.weight)
    width=src.spec['moe']['ffn_hidden'];selection=[[[i%2,i] for i in range(width)] for _ in src.blocks]
    w,r=build_shared_growth(src,dst,channel_map=selection);load_shared_growth(src,dst,w,r,channel_map=selection)
    for layer in range(len(src.blocks)):
        for i in range(width):
            assert torch.equal(dst.blocks[layer].moe.shared[0].down.weight[:,i],src.blocks[layer].moe.experts[i%2].down.weight[:,i])
    assert tree_sha256(src.state_dict())==before

def test_shared_is_always_on_and_trainable_even_when_router_choice_changes():
    _,_,dst,_,_,_=setup_pair();calls=[]
    hooks=[block.moe.shared[0].register_forward_hook(lambda m,a,o:calls.append(len(a[0]))) for block in dst.blocks]
    x=torch.arange(16).reshape(2,8)%31;valid=torch.ones_like(x,dtype=torch.bool);valid[1,-1]=False
    for sampled in [False,True]:
        dst.zero_grad(set_to_none=True);dst.set_route_sampling(sampled);dst(x,valid).sum().backward()
        for block in dst.blocks:
            for p in block.moe.shared[0].parameters():assert p.grad is not None and torch.count_nonzero(p.grad)>0
    assert calls==[16]*4
    for h in hooks:h.remove()

def test_shared_gets_fresh_momentum_and_existing_roles_keep_real_state():
    src,old,dst,new,receipt,migration=setup_pair();srcm,_=optimizer_members(src,old);dstm,_=optimizer_members(dst,new)
    for name,(kind,opt,param) in dstm.items():
        if '.shared.' in name:assert kind=='muon' and not opt.state.get(param)
        else:
            _,a,b=srcm[name];assert tree_sha256(opt.state.get(param,{}))==tree_sha256(a.state.get(b,{}))
    assert migration['reset_parameters']==len(dst.blocks)*3
    assert migration['copied_parameters']>0

def test_bad_map_tampered_receipt_and_missing_keys_reject_before_mutation():
    src,_,dst,_,receipt,_=setup_pair();w,r=build_shared_growth(src,dst);before=tree_sha256(dst.state_dict())
    bad=copy.deepcopy(w);bad.pop(next(iter(bad)))
    with pytest.raises(ValueError):load_shared_growth(src,dst,bad,r)
    bad=copy.deepcopy(w);bad['blocks.0.moe.shared.0.gate.weight'][0,0]+=1
    with pytest.raises(ValueError):load_shared_growth(src,dst,bad,r)
    rr=copy.deepcopy(r);rr['policy']='unverified'
    with pytest.raises(ValueError):load_shared_growth(src,dst,w,rr)
    for selection in [[],[[[0,0]]*4]*2,[[[999,i] for i in range(4)]]*2]:
        with pytest.raises(ValueError):build_shared_growth(src,dst,channel_map=selection)
    assert tree_sha256(dst.state_dict())==before

def test_shared_survives_later_expert_growth_unchanged():
    _,_,src,_,_,_=setup_pair();spec=copy.deepcopy(src.spec);spec['moe']['num_experts']=16
    with patch('week2.kas_v2.initialize_prior',return_value={'test_only':True}):dst=LanguageModel(spec,src.embedding.rows.numpy(),src.embedding.lengths.numpy())
    w,r=build_expert_growth(src,dst,seed=77);load_expert_growth(src,dst,w,r,seed=77)
    for key,value in src.state_dict().items():
        if '.shared.' in key:assert torch.equal(value,dst.state_dict()[key])

def test_shared_stage_checkpoint_restores_real_momentum_and_next_update():
    _,_,m,o,receipt,migration=setup_pair();s=stream_for();state=progress();lineage={'shared_receipt':receipt,'optimizer_migration':migration}
    for _ in range(2):update(m,o,s,state,'upcycle')
    identity=identity_for('upcycle',m,lineage)
    with tempfile.TemporaryDirectory() as temp:
        save_stage_checkpoint(Path(temp),m,o,s,identity,state)
        update(m,o,s,state,'upcycle');expected=tree_sha256((m.state_dict(),o.state_dict(),s.state_dict(),state,_capture_rng()))
        other=target_for(model_for('upcycle'));opt=optimizer_for(other);stream=stream_for()
        restored=load_stage_checkpoint(Path(temp),other,opt,stream,identity)
        update(other,opt,stream,restored['progress'],'upcycle')
        assert tree_sha256((other.state_dict(),opt.state_dict(),stream.state_dict(),restored['progress'],_capture_rng()))==expected

def test_native_shared_stage_schema_and_conversion(tmp_path):
    from test_week2_growth_native import NativeGrowthTests
    fixture=NativeGrowthTests('test_declared_stage_roundtrip');fixture.setUp()
    try:
        src,opt,dst,_,_,_=setup_pair();stream=stream_for();state=progress()
        update(src,opt,stream,state,'upcycle')
        parent=fixture.root/'shared-parent';template=fixture.root/'shared-template'
        fixture.snapshot(parent,src,opt,stream,state,fixture.stage)
        stage=dict(schema_version=1,kind='shared',stage_id='shared',parent={'checkpoint_sha256':file_sha256(parent/'checkpoint.pt'),'manifest_sha256':file_sha256(parent/'manifest.json')},conversion={})
        declaration=tmp_path/'shared.json';declaration.write_text(json.dumps(stage));assert read_stage(declaration)==stage
        fixture.snapshot(template,dst,optimizer_for(dst),stream_for(),progress(),stage)
        with patch('week2.kas_v2.initialize_prior',return_value={'test_only':True}):result=convert_native_stage(parent,template,fixture.root/'shared-converted',fixture.artifacts)
        assert result['status']=='PREPARED_NOT_TRAINED'
        ck=torch.load(fixture.root/'shared-converted/checkpoint.pt',weights_only=False)
        assert ck['step']==0 and ck['growth_native']['lineage']['optimizer_migration']['reset_parameters']==len(src.blocks)*3
    finally:fixture.doCleanups()


def test_shared_stage_is_accepted_in_frozen_study_graph():
    from week2.growth_study import _stage_graph
    nodes=[dict(id='dense',kind='dense'),dict(id='moe',kind='upcycle',parent='dense',conversion={'seed_offset':1}),dict(id='shared',kind='shared',parent='moe',conversion={})]
    assert _stage_graph({'stages':nodes})==nodes
