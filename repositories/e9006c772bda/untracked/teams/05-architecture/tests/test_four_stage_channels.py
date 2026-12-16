"""Tiny trained dense->selected-shared MoE->depth->experts mechanics, not quality evidence."""
import copy
from unittest.mock import patch
import torch,pytest
from growth_recovery_fixture import model_for,optimizer_for,stream_for,progress,update
from week2.model import LanguageModel
from week2.growth_dense_channels import build_dense_channel_upcycle,load_dense_channel_upcycle
from week2.growth_selection import select_shared_channels
from week2.growth_depth import build_depth_growth,load_depth_growth
from week2.growth_experts import build_expert_growth,load_expert_growth
from week2.growth_optimizer import migrate_optimizer_state,tree_sha256

def make(src,spec):
 with patch('week2.kas_v2.initialize_prior',return_value={'test_only':True}):return LanguageModel(spec,src.embedding.rows.numpy(),src.embedding.lengths.numpy())
def clear(m):
 m.clear_router_bias_load()
 for block in m.blocks:block.moe.expert_load=None
@pytest.mark.parametrize('informed',[False,True])
def test_trained_four_stage_selected_channels(informed):
 torch.set_num_threads(1);torch.manual_seed(12);src=model_for('dense');opt=optimizer_for(src);stream=stream_for();status=progress();update(src,opt,stream,status,'dense');clear(src)
 x=torch.arange(8).reshape(1,8);batches=[dict(domain=d,sample_ids=[d],x=x,valid=torch.ones_like(x,dtype=torch.bool)) for d in ['code','english']]
 selected,cal=select_shared_channels(src,batches,domains=['code','english'],training_pin=dict(role='training_calibration',heldout_used=False,pool_sha256='a'*64),selection_width=8)
 assert len(selected[0])==8 and cal['source_state_sha256']
 spec=copy.deepcopy(src.spec);spec['moe'].update(num_experts=8,top_k=2,num_shared=1,ffn_hidden=3,shared_ffn_hidden=8)
 dst=make(src,spec);kwargs=dict(seed=8,channel_map=selected if informed else None);w,r=build_dense_channel_upcycle(src,dst,**kwargs);load_dense_channel_upcycle(src,dst,w,r,**kwargs)
 new=optimizer_for(dst);migrate_optimizer_state(src,dst,opt,new,r)
 for layer,block in enumerate(dst.blocks):
  indices=[c for _,c in selected[layer]] if informed else list(range(8))
  assert torch.equal(block.moe.shared[0].up.weight,src.blocks[layer].moe.experts[0].up.weight[indices])
 update(dst,new,stream,progress(),'upcycle');clear(dst)
 spec=copy.deepcopy(dst.spec);spec.update(n_layer=3,attn_pattern=['G']*3);deep=make(dst,spec)
 w,r=build_depth_growth(dst,deep,layer_map=[0,0,1]);load_depth_growth(dst,deep,w,r,layer_map=[0,0,1]);deepopt=optimizer_for(deep);migrate_optimizer_state(dst,deep,new,deepopt,r)
 update(deep,deepopt,stream,progress(),'depth_stack');clear(deep)
 spec=copy.deepcopy(deep.spec);spec['moe']['num_experts']=16;grown=make(deep,spec)
 w,r=build_expert_growth(deep,grown,seed=9);load_expert_growth(deep,grown,w,r,seed=9);grownopt=optimizer_for(grown);migrate_optimizer_state(deep,grown,deepopt,grownopt,r)
 for k,v in deep.state_dict().items():
  if '.shared.' in k:assert torch.equal(v,grown.state_dict()[k])
 update(grown,grownopt,stream,progress(),'expert_warm')
 assert r['parent_map']==list(range(8))*2
