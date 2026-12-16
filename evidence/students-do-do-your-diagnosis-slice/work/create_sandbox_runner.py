import pathlib
B=pathlib.Path.cwd();R=B/'outputs/team5-architecture-sandbox-2026-10-25';O=B/'outputs/team5-config-v0-submission/teams/05-architecture/harness/train.py'
s=O.read_text();s=s.replace('from common import read_config,parameter_estimate,sha256,exact_byte_buffers,verify_dataset_file','from check_config import load_config as read_config\nfrom input_utils import sha256,exact_byte_buffers,verify_dataset_file')
s=s.replace("'configs/tiny_v0.yaml'","'configs/config.json'")
s=s.replace("p.add_argument('--backend',choices=['plain','ddp'],default='plain')","p.add_argument('--backend',choices=['plain','ddp'],default=None)")
s=s.replace("args=p.parse_args();c=read_config(args.config)","args=p.parse_args();c=read_config(args.config)\n    args.backend=args.backend or c['training']['backend']")
s=s.replace("parameter_estimate=parameter_estimate(c)","note='Static config/source validation only; actual parameter count recorded when instantiated'")
s=s.replace("from model import Model","from model import Model,parameter_groups,lr_at")
s=s.replace("if sum(v.numel() for v in model.parameters())!=parameter_estimate(c)['total']:raise RuntimeError('Parameter estimate mismatch')","parameter_count=sum(v.numel() for v in model.parameters())\n    groups,group_names=parameter_groups(model,t['weight_decay'])")
s=s.replace("optimizer=torch.optim.AdamW(model.parameters(),", "optimizer=torch.optim.AdamW(groups,")
s=s.replace("parameters=parameter_estimate(c),effective_global_batch", "parameters=dict(total=parameter_count,output_head=base.head.weight.numel()),optimizer_groups=group_names,config_file_sha256=sha256(args.config),effective_global_batch")
s=s.replace("if sha256(tokenizer)!=manifest['tokenizer_sha256']:","if sha256(tokenizer)!=c['tokenizer']['sha256']:raise ValueError('Tokenizer differs from config pin')\n    if sha256(tokenizer)!=manifest['tokenizer_sha256']:")
s=s.replace("exact_byte_buffers(tokenizer)\n", "exact_byte_buffers(tokenizer,c['model']['pos_dim'])\n")
s=s.replace("if world>1 and args.backend=='plain':raise ValueError('Choose ddp or deepspeed for multi-process runs')", "if world>1 and args.backend=='plain':raise ValueError('Choose ddp for multi-process runs')")
s=s.replace("optimizer.zero_grad(set_to_none=True)","learning_rate=lr_at(t,step)\n        for group in optimizer.param_groups:group['lr']=learning_rate\n        optimizer.zero_grad(set_to_none=True)")
s=s.replace("scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(base.parameters(),t['gradient_clip'],error_if_nonfinite=True)\n        scaler.step(optimizer);scaler.update()", "scaler.unscale_(optimizer)\n        gradient_norm=torch.nn.utils.clip_grad_norm_(base.parameters(),t['gradient_clip'],error_if_nonfinite=True).item()\n        before={name:p.detach().clone() for name,p in base.named_parameters()}\n        scaler.step(optimizer);scaler.update()\n        update_ratios={}\n        for name,p in base.named_parameters():\n            if not torch.isfinite(p).all():raise RuntimeError('Nonfinite parameter: '+name)\n            old=before[name];update_ratios[name]=((p.detach()-old).norm()/old.norm().clamp_min(1e-12)).item()\n        del before")
s=s.replace("learning_rate=t['learning_rate'],", "learning_rate=learning_rate,gradient_norm_before_clip=gradient_norm,gradient_clipped=gradient_norm>t['gradient_clip'],update_weight_ratio=update_ratios,")
s=s.replace("train.close();validation.close()", "# Stable raw tensor fingerprint, independent of checkpoint ZIP timestamps.\n    import hashlib\n    state_hash=hashlib.sha256()\n    for name,value in sorted(base.state_dict().items()):\n        state_hash.update(name.encode());state_hash.update(str(value.dtype).encode());state_hash.update(str(tuple(value.shape)).encode());state_hash.update(value.detach().cpu().contiguous().numpy().tobytes())\n    train.close();validation.close()")
s=s.replace("if rank==0:(out/'COMPLETED.json').write_text(json.dumps(dict(steps=t['steps'],status='COMPLETE')),encoding='utf-8')", "if rank==0:\n        torch.save(dict(model=base.state_dict(),config=c),out/'model_final.pt')\n        (out/'COMPLETED.json').write_text(json.dumps(dict(steps=t['steps'],status='COMPLETE',state_sha256=state_hash.hexdigest())),encoding='utf-8')")
(R/'harness/train.py').write_text(s)
# Unmodified comparator scope: within same-source/config pair only.
import shutil
shutil.copy2(O.parent/'compare_runs.py',R/'harness/compare_runs.py')
print('Created independent runner')
