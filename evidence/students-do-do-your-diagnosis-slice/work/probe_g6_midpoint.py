from pathlib import Path
import sys,torch,copy,json
root=Path('outputs/lab-review-2026-10-30').resolve();sys.path.insert(0,str(root/'snapshot/teams/06-performance'))
from models.config import ModelConfig
from models.gpt import Block
from models.reversible import ReversibleStack,plain_forward,reconstruction_error
c=ModelConfig(vocab_size=64,block_size=8,n_layer=3,n_head=4,n_kv_head=2,n_embd=32,mlp_ratio=2,ffn='moe',moe=dict(num_experts=4,top_k=2,num_shared=1,bias_gamma=.01,dispatch='loop'),reversible=True)
torch.set_num_threads(1);torch.manual_seed(1234);blocks=torch.nn.ModuleList(Block(c,i) for i in range(3));plain=copy.deepcopy(blocks);x=torch.randn(2,8,32,requires_grad=True);xp=x.detach().clone().requires_grad_(True)
y=ReversibleStack.apply(x,blocks);yp=plain_forward(xp,plain);y.square().mean().backward();yp.square().mean().backward()
relative=lambda a,b:float((a-b).norm()/b.norm().clamp_min(1e-12))
maxgrad=max(relative(a.grad,b.grad) for a,b in zip(blocks.parameters(),plain.parameters()) if a.grad is not None and b.grad is not None)
r={'scope':'Fresh controlled CPU FP32 three-layer MoE midpoint probe, custom backward versus ordinary autograd; not a full G6 pytest run or independent FP64 oracle','output_relative_error':relative(y,yp),'input_gradient_relative_error':relative(x.grad,xp.grad),'max_parameter_gradient_relative_error':maxgrad,'reconstruction_error':reconstruction_error(x.detach(),blocks),'implementation_present':True}
(root/'checks/g6_midpoint_probe.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
