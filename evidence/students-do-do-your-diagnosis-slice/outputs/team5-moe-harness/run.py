"""Explicit opt-in training runner. Default invocation only prints static design info."""
import argparse,hashlib,json,os,pathlib,sys,time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from common import read_config,parameter_estimate,sha256,exact_byte_buffers,verify_dataset_file

def validate_inputs(c,data_dir,tokenizer):
    root=pathlib.Path(data_dir);manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    if sha256(tokenizer)!=manifest['tokenizer_sha256']:raise ValueError('Tokenizer fingerprint differs from dataset')
    exact_byte_buffers(tokenizer)
    for name,info in manifest['files'].items():
        verify_dataset_file(root,name,info)
    if manifest['tokenizer_vocab_size']!=c['model']['vocab_size']:raise ValueError('Vocabulary mismatch')
    return manifest

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',default='configs/config_v0.yaml');p.add_argument('--data-dir');p.add_argument('--tokenizer')
    p.add_argument('--out');p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--backend',choices=['plain','ddp','deepspeed'],default='plain')
    p.add_argument('--train',action='store_true');p.add_argument('--check-inputs',action='store_true')
    args=p.parse_args();c=read_config(args.config)
    if not args.train:
        result=dict(status='NO_TRAINING',parameter_estimate=parameter_estimate(c),config=c)
        if args.check_inputs:
            if not args.data_dir or not args.tokenizer:p.error('Input check requires --data-dir and --tokenizer')
            validate_inputs(c,args.data_dir,args.tokenizer);result['input_checks']='PASS'
        print(json.dumps(result,indent=2));return
    if not args.out or not args.data_dir or not args.tokenizer:p.error('Training requires --out, --data-dir and --tokenizer')
    dataset_manifest=validate_inputs(c,args.data_dir,args.tokenizer)
    import contextlib,random,subprocess
    import numpy as np
    import torch
    import torch.distributed as dist
    from model import Model
    from data import Windows,batch_indices
    world=int(os.environ.get('WORLD_SIZE','1'));rank=int(os.environ.get('RANK','0'));local=int(os.environ.get('LOCAL_RANK','0'))
    if world>1 and args.backend=='plain':raise ValueError('Choose ddp or deepspeed for multi-process runs')
    if args.backend=='deepspeed' and args.device!='cuda':raise ValueError('DeepSpeed path targets Linux CUDA')
    if args.device=='cuda':
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        torch.cuda.set_device(local);device=torch.device('cuda',local)
    else:device=torch.device('cpu')
    if world>1 or args.backend=='deepspeed':
        dist.init_process_group(backend='nccl' if device.type=='cuda' else 'gloo')
    t=c['training'];denom=world*t['micro_batch']
    if t['global_batch']%denom:raise ValueError('global_batch must divide world_size * micro_batch exactly')
    accumulation=t['global_batch']//denom
    if accumulation<1 or t['eval_windows']%world:raise ValueError('Invalid accumulation or eval_windows/world_size')
    random.seed(t['seed']);np.random.seed(t['seed']);torch.manual_seed(t['seed']);torch.set_num_threads(1)
    if device.type=='cuda':torch.cuda.manual_seed_all(t['seed'])
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    # Force reference math attention; optimized attention is a separate measured arm.
    from torch.nn.attention import sdpa_kernel,SDPBackend
    attention_context=sdpa_kernel([SDPBackend.MATH]);attention_context.__enter__()
    precision=t['precision']
    if precision not in ('fp32','fp16'):raise ValueError('Only fp32/fp16 implemented')
    if precision=='fp16' and device.type!='cuda':raise ValueError('FP16 pilot requires CUDA')
    def autocast():return torch.autocast(device_type='cuda',dtype=torch.float16) if precision=='fp16' else contextlib.nullcontext()
    model=Model(c,args.tokenizer).to(device)
    if sum(v.numel() for v in model.parameters())!=parameter_estimate(c)['total']:raise RuntimeError('Parameter estimate mismatch')
    optimizer=torch.optim.AdamW(model.parameters(),lr=t['learning_rate'],betas=(t['beta1'],t['beta2']),eps=t['eps'],weight_decay=t['weight_decay'],foreach=False)
    base=model
    if args.backend=='ddp' and world>1:
        model=torch.nn.parallel.DistributedDataParallel(model,device_ids=[local] if device.type=='cuda' else None,broadcast_buffers=False)
    if args.backend=='deepspeed':
        import deepspeed
        from deepspeed.utils import set_z3_leaf_modules
        from model import Top1MoE
        set_z3_leaf_modules(base,[Top1MoE])
        ds=dict(train_micro_batch_size_per_gpu=t['micro_batch'],gradient_accumulation_steps=accumulation,
            train_batch_size=t['global_batch'],gradient_clipping=t['gradient_clip'],zero_optimization=dict(stage=3),
            fp16=dict(enabled=precision=='fp16'),bf16=dict(enabled=False),steps_per_print=100000)
        model,optimizer,_,_=deepspeed.initialize(model=base,optimizer=optimizer,config=ds,dist_init_required=False)
    scaler=torch.amp.GradScaler('cuda',enabled=(precision=='fp16' and args.backend!='deepspeed'))
    train=Windows(args.data_dir,'train',c['model']['context_length']);validation=Windows(args.data_dir,'validation',c['model']['context_length'])
    if len(validation.windows)<t['eval_windows']:raise ValueError('Not enough validation windows for fixed subset')
    out=pathlib.Path(args.out)
    if rank==0:out.mkdir(parents=True,exist_ok=False)
    if dist.is_initialized():dist.barrier()
    try:
        commit=subprocess.check_output(['git','rev-parse','HEAD'],stderr=subprocess.DEVNULL,text=True).strip()
        dirty=bool(subprocess.check_output(['git','status','--porcelain'],text=True).strip())
    except (OSError,subprocess.CalledProcessError):commit,dirty=None,None
    code_files=sorted(pathlib.Path(__file__).parent.glob('*.py'))+sorted((pathlib.Path(__file__).parent/'vendor/kronecker_embeddings').glob('*.py'))
    manifest=dict(config=c,backend=args.backend,world_size=world,device=args.device,precision=precision,
        gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None,torch_version=str(torch.__version__),cuda_version=torch.version.cuda,
        python_version=sys.version,tokenizer_sha256=sha256(args.tokenizer),dataset_manifest_sha256=sha256(pathlib.Path(args.data_dir)/'manifest.json'),
        source_hashes={str(f.relative_to(pathlib.Path(__file__).parent)):sha256(f) for f in code_files},commit=commit,working_tree_dirty=dirty,
        parameters=parameter_estimate(c),effective_global_batch=t['global_batch'],gradient_accumulation=accumulation,
        fixed_validation='First eval_windows document windows from the separate validation split; token-weighted cross-entropy',
        clock='Per optimizer step; includes transfers and reductions, excludes setup/evaluation/checkpoint writes',status='TRAINING_REQUESTED')
    if rank==0:(out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    files={name:(out/(name+'.jsonl')).open('w',encoding='utf-8') for name in ['metrics','loss_trace','validation_trace']} if rank==0 else {}
    def log(name,record,flush=False):
        if rank==0:
            files[name].write(json.dumps(record,sort_keys=True)+'\n')
            if flush:files[name].flush()
    def reduce(x):
        if dist.is_initialized():dist.all_reduce(x)
        return x
    def batch(indices,data):
        x,y=data.batch(indices);return torch.from_numpy(x).to(device),torch.from_numpy(y).to(device)
    @torch.no_grad()
    def evaluate(step):
        model.eval();result=torch.zeros(2,device=device,dtype=torch.float64)
        for index in range(rank,t['eval_windows'],world):
            x,y=batch([index],validation)
            with autocast():loss,_,_=model(x,y)
            result+=torch.stack((loss.detach().double(),y.ne(-100).sum().double()))
        reduce(result);value=(result[0]/result[1]).item()
        if not np.isfinite(value):raise RuntimeError('Non-finite validation loss')
        log('validation_trace',dict(step=step,val_loss_ntp=value,valid_tokens=int(result[1].item())),True);model.train()
    evaluate(0)
    for step in range(t['steps']):
        if device.type=='cuda':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats(device)
        start=time.perf_counter()
        batches=[batch(batch_indices(step,m,rank,world,t['global_batch'],t['micro_batch'],len(train.windows),t['seed']),train) for m in range(accumulation)]
        total_tokens=reduce(sum(y.ne(-100).sum() for _,y in batches)).item()
        if not total_tokens:raise RuntimeError('Empty training batch')
        values=torch.zeros(2,device=device,dtype=torch.float64);routes=torch.zeros(c['model']['layers'],c['model']['experts'],device=device)
        if args.backend!='deepspeed':optimizer.zero_grad(set_to_none=True)
        for x,y in batches:
            with autocast():
                ntp,aux,counts=model(x,y);n=y.ne(-100).sum()
                # DDP averages gradients. Normalize by global VALID target count, not padded positions.
                objective=(ntp+t['router_aux_coefficient']*aux*n)*(world/total_tokens)
            if args.backend=='deepspeed':
                # Engine divides by GAS; compensate because objective already uses global token normalization.
                model.backward(objective*accumulation);model.step()
            else:scaler.scale(objective).backward()
            values+=torch.stack((ntp.detach().double(),(aux.detach()*n).double()));routes+=counts.detach()
        if args.backend!='deepspeed':
            scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(base.parameters(),t['gradient_clip'],error_if_nonfinite=True)
            scaler.step(optimizer);scaler.update()
        reduce(values);reduce(routes)
        if device.type=='cuda':torch.cuda.synchronize()
        elapsed=time.perf_counter()-start;duration=torch.tensor(elapsed,device=device,dtype=torch.float64)
        if dist.is_initialized():dist.all_reduce(duration,op=dist.ReduceOp.MAX)
        ntp_loss=values[0].item()/total_tokens;aux_loss=values[1].item()/total_tokens;loss=ntp_loss+t['router_aux_coefficient']*aux_loss
        if not np.isfinite(loss):raise RuntimeError('Non-finite training loss')
        trace=dict(step=step+1,loss_ntp=ntp_loss,router_aux_loss=aux_loss,loss=loss)
        flush=(step+1)%t['flush_every']==0
        log('loss_trace',trace,flush)
        log('metrics',dict(trace,tokens_per_second=total_tokens/duration.item(),valid_tokens=int(total_tokens),learning_rate=t['learning_rate'],
            peak_memory_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None,
            router_counts=routes.long().cpu().tolist()),flush)
        if (step+1)%t['eval_every']==0 or step+1==t['steps']:evaluate(step+1)
    train.close();validation.close()
    for handle in files.values():handle.flush();handle.close()
    if rank==0:(out/'COMPLETED.json').write_text(json.dumps(dict(steps=t['steps'],status='COMPLETE')),encoding='utf-8')
    attention_context.__exit__(None,None,None)
    if dist.is_initialized():dist.destroy_process_group()

if __name__=='__main__':main()
