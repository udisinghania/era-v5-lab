"""Use the lab's G5 components on TPU; qualify the actual hardware before scale."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
HARNESS=ROOT/'teams/05-architecture/harness'
if not HARNESS.exists():
    HARNESS=Path(os.environ.get('G5_HARNESS',''))
sys.path.insert(0,str(HARNESS))
import numpy as np
import torch
from week2.artifacts import Artifacts,P1536_SHA256
from week2.data import BatchStream,DocumentWindows
from week2.model import LanguageModel
from week2.optim import build_optimizer,lr_scale
from week2.shard_windows import ShardWindows
from week2.growth_study import freeze,load_frozen,read_json,write_json,seal,stage_record,expected_sampler,sampler_hash
from week2.growth_optimizer import audit_optimizer,migrate_optimizer_state,tree_sha256
from week2.growth_reference import state_sha256
from launch_growth_study import run_lock
from tpu_runtime import Runtime,versions,launch
from tpu_support import (file_sha,cpu_tree,atomic_save,build_codes,attach_tables,
                         static_loss,TpuOptimizer,strict_restore_model,validate_optimizer_state)


def artifact_set(manifest):
    inputs=manifest['payload']['inputs']
    return Artifacts(inputs['tokenizer']['path'],inputs['byte_table']['path'],expected_tokenizer_sha=P1536_SHA256)


def strict_checkpoint(folder,manifest,key,world):
    folder=Path(folder);commit=read_json(folder/'COMMIT.json')
    if commit.get('study')!=manifest['sha256'] or commit.get('stage')!=key or commit.get('world')!=world:
        raise ValueError('Checkpoint study/stage/topology mismatch')
    for name,want in commit['files'].items():
        if Path(name).name!=name or file_sha(folder/name)!=want:raise ValueError('Checkpoint checksum mismatch: '+name)
    state=torch.load(folder/'state.pt',map_location='cpu',weights_only=False)
    if (state['study']!=manifest['sha256'] or state['stage']!=key or state['step']!=commit['step']
            or state['world']!=world):raise ValueError('Checkpoint metadata mismatch')
    return state,commit


def latest(folder,manifest,key,world):
    path=folder/'latest.json'
    if not path.exists():return None
    pointer=read_json(path)
    name=pointer['folder']
    if Path(name).name!=name:raise ValueError('Invalid checkpoint pointer')
    target=folder/name
    if file_sha(target/'COMMIT.json')!=pointer['sha256']:raise ValueError('Checkpoint commit changed')
    state,commit=strict_checkpoint(target,manifest,key,world)
    return state,target


def next_batch_hash(stream):
    state=stream.state_dict()
    try:batch=stream.next('cpu')
    finally:stream.load_state_dict(state)
    return tree_sha256(batch)


def retention(folder,keep=2):
    """Delete only known files in old committed steps, under this stage root."""
    folder=Path(folder).resolve()
    steps=sorted(p for p in folder.glob('step-*') if p.is_dir() and (p/'COMMIT.json').exists())
    for old in steps[:-keep]:
        if old.resolve().parent!=folder:raise ValueError('Retention escaped stage root')
        commit=read_json(old/'COMMIT.json')
        allowed=set(commit['files'])|{'COMMIT.json'}
        if {p.name for p in old.iterdir()}!=allowed:continue
        for name in allowed:
            if Path(name).name!=name:raise ValueError('Invalid retained filename')
            (old/name).unlink()
        old.rmdir()


def construct_cpu(manifest,stage,artifacts,lineage_root,world):
    cfg=stage['resolved_config'];model=LanguageModel(cfg['model'],artifacts.bytes,artifacts.lengths)
    initial=None;lineage={}
    if stage['parent']:
        parent_stage=stage_record(manifest,stage['parent'])
        parent_folder=Path(lineage_root)/stage['parent']
        complete=read_json(parent_folder/'completed.json')
        if complete.get('study')!=manifest['sha256'] or complete.get('quality_result') is not True:
            raise ValueError('Parent has not completed its declared budget and evaluation')
        parent_state,parent_commit=strict_checkpoint(parent_folder/complete['folder'],manifest,stage['parent'],world)
        if file_sha(parent_folder/complete['folder']/'COMMIT.json')!=complete['checkpoint_sha256']:
            raise ValueError('Completed parent commit changed')
        source=LanguageModel(parent_stage['resolved_config']['model'],artifacts.bytes,artifacts.lengths)
        strict_restore_model(source,parent_state['model'])
        source_optim=validate_optimizer_state(source,parent_stage['resolved_config']['optim'],parent_state['optimizer'])
        target_optim=build_optimizer(model,cfg['optim'])
        if stage['kind']=='continue':
            if source.spec!=model.spec:raise ValueError('Continuation changes model specification')
            strict_restore_model(model,source.state_dict())
            target_optim.load_state_dict(parent_state['optimizer'])
            # Keep the target's declared schedule/peaks at the growth boundary.
            for kind,opt in target_optim.named:
                for group in opt.param_groups:
                    group['lr']=group['base_lr']=cfg['optim']['muon_lr' if kind=='muon' else 'lr']
            conversion=dict(kind='same_model_continuation')
        else:
            module={'upcycle':'growth_sparse','depth':'growth_depth','experts':'growth_experts'}[stage['kind']]
            names={'upcycle':('build_sparse_upcycle','load_sparse_upcycle'),
                   'depth':('build_depth_growth','load_depth_growth'),
                   'experts':('build_expert_growth','load_expert_growth')}[stage['kind']]
            import importlib
            adapter=importlib.import_module('week2.'+module)
            mapped,conversion=getattr(adapter,names[0])(source,model,**stage['conversion'])
            getattr(adapter,names[1])(source,model,mapped,conversion,**stage['conversion'])
            migrate_optimizer_state(source,model,source_optim,target_optim,conversion)
        initial=cpu_tree(target_optim.state_dict())
        lineage=dict(parent=stage['parent'],parent_commit_sha256=file_sha(parent_folder/complete['folder']/'COMMIT.json'),
                     parent_folder=str(parent_folder/complete['folder']),
                     conversion=conversion,source_cumulative_tokens=parent_stage['cumulative_loss_targets'])
    return model,initial,lineage


def evaluate_full(model,val,runtime):
    """Same official bytes and slices; fixed padded rows, all tokens scored once."""
    model.eval();totals={};nats=[];count=0;byte_count=0
    with torch.no_grad():
        for i in range(len(val.windows)):
            x,y,_=val.batch([i],runtime.device)
            with runtime.amp():loss=static_loss(model,x,y)
            runtime.sync();number=float(loss.cpu())
            if not math.isfinite(number):raise ValueError('Nonfinite heldout loss')
            row=val.windows[i];size=sum(row[2]);tokens=len(row[1]);name=val.window_slices[i]
            target=totals.setdefault(name,dict(nats=[],bytes=0,tokens=0))
            target['nats'].append(number);target['bytes']+=size;target['tokens']+=tokens
            nats.append(number);byte_count+=size;count+=tokens
    if byte_count!=getattr(val,'encoded_bytes',val.raw_bytes):raise ValueError('Heldout byte conservation failed')
    result=dict(nll_nats=math.fsum(nats),utf8_bytes=val.raw_bytes,scored_tokens=count)
    result['bpb']=result['nll_nats']/math.log(2)/val.raw_bytes
    result['slices']={}
    for name,total in totals.items():
        if total['bytes']!=getattr(val,'slice_encoded_bytes',val.slice_raw_bytes)[name]:raise ValueError('Slice byte mismatch')
        result['slices'][name]=math.fsum(total['nats'])/math.log(2)/val.slice_raw_bytes[name]
    if len(result['slices'])!=15:raise ValueError('Expected all 15 official heldout slices')
    model.train();return result


def worker(index,args):
    for flag in ['XLA_USE_BF16','XLA_DOWNCAST_BF16']:
        if os.environ.get(flag,'').lower() in ('1','true'):
            raise ValueError(flag+' would change FP32 resident-state semantics; disable it before starting the TPU runtime')
    torch.use_deterministic_algorithms(True)
    runtime=Runtime(args.backend,Path(args.run_root).parent/'compile-cache')
    if runtime.world!=args.chips:raise ValueError(f'Expected {args.chips} TPU workers, got {runtime.world}')
    manifest=load_frozen(args.manifest);stage=stage_record(manifest,args.stage)
    p=manifest['payload'];cfg=stage['resolved_config']
    if p['tpu_environment']!=versions(args.backend):raise ValueError('TPU software environment changed')
    if p['tpu_chips']!=runtime.world:raise ValueError('Frozen TPU topology changed')
    if p['launch_blockers']:raise ValueError('Frozen input/checkpoint prerequisites are incomplete')
    if args.stop_after is None and args.backend=='cpu-test':raise ValueError('CPU backend is tests only')
    if args.stop_after is not None and not 1<=args.stop_after<=16:raise ValueError('Validation interruption is bounded to 16 updates')
    if args.stop_after is None:
        proof=read_json(Path(args.run_root).parent/'qualification'/f'{args.stage}.json')
        if (proof.get('study')!=manifest['sha256'] or proof.get('passed') is not True
                or proof.get('seal')!=seal({k:v for k,v in proof.items() if k!='seal'})):
            raise ValueError('This stage needs a passing TPU stop/resume comparison before scale')
    folder=Path(args.run_root)/args.stage
    if (folder/'completed.json').exists():
        complete=read_json(folder/'completed.json')
        state,_=strict_checkpoint(folder/complete['folder'],manifest,args.stage,runtime.world)
        if (complete['checkpoint_sha256']!=file_sha(folder/complete['folder']/'COMMIT.json')
                or complete['evaluation_sha256']!=file_sha(folder/'evaluation.json')
                or state['step']!=stage['budget']['steps'] or state['tokens']!=stage['budget']['loss_targets']):
            raise ValueError('Completed stage evidence changed')
        if runtime.rank==0:print('Verified completed stage; skipping '+args.stage,flush=True)
        runtime.barrier('verified-skip-'+args.stage);return
    random.seed(stage['seed']);np.random.seed(stage['seed']);torch.manual_seed(stage['seed'])
    runtime.seed_device(stage['seed']+100003*runtime.rank)
    artifacts=artifact_set(manifest)
    train=ShardWindows(p['inputs']['train']['path'],artifacts,cfg['model']['block_size'],study=manifest)
    val=DocumentWindows(p['inputs']['heldout']['path'],artifacts,cfg['model']['block_size'],require_ids=True,
                        sources_path=p['inputs']['heldout_sources']['path'])
    if train.document_hashes&val.document_hashes:raise ValueError('Training/heldout exact overlap')
    stream=BatchStream(train,cfg['run']['batch_size'],stage['seed'])
    if cfg['run']['batch_size']%runtime.world:raise ValueError('Global batch must divide across TPU workers')
    folder.mkdir(parents=True,exist_ok=True)
    restored=latest(folder,manifest,args.stage,runtime.world)
    completed=tokens=0;history=[];lineage={};initial=None
    if restored:
        state,checkpoint_folder=restored
        model=LanguageModel(cfg['model'],artifacts.bytes,artifacts.lengths)
        strict_restore_model(model,state['model'])
        validate_optimizer_state(model,cfg['optim'],state['optimizer'])
        initial=state['optimizer'];completed=state['step'];tokens=state['tokens'];history=state['history'];lineage=state['lineage']
        stream.load_state_dict(state['sampler'])
        if next_batch_hash(stream)!=state['next_batch']:raise ValueError('Restored next batch changed')
    else:
        model,initial,lineage=construct_cpu(manifest,stage,artifacts,args.lineage_root or args.run_root,runtime.world)
        state=expected_sampler(manifest,args.stage);state['order']=state['order'].tolist();stream.load_state_dict(state)
    if model.parameter_count()!=stage['parameter_count']:raise ValueError('Model size changed')
    if sampler_hash(stream.state_dict())!=sampler_hash(expected_sampler(manifest,args.stage,completed)):
        raise ValueError('Sampler position differs from the frozen exposure')
    inputs=p['inputs']
    input_codes=torch.from_numpy(np.load(inputs['tpu_input_codes']['path'],mmap_mode='c'))
    head_codes=torch.from_numpy(np.load(inputs['tpu_head_codes']['path'],mmap_mode='c'))
    attach_tables(model,input_codes,head_codes,runtime.device)
    optimizer=TpuOptimizer(model,cfg['optim'],stage['budget']['steps'],completed)
    if initial is not None:optimizer.load_state_dict(initial)
    runtime.sync()
    if restored:
        rng=torch.load(checkpoint_folder/f'rng-{runtime.rank}.pt',weights_only=False,map_location='cpu')
        runtime.restore_rng(rng)
    elif stage['parent']:
        rng=torch.load(Path(lineage['parent_folder'])/f'rng-{runtime.rank}.pt',weights_only=False,map_location='cpu')
        runtime.restore_rng(rng)
    steps=min(stage['budget']['steps'],args.stop_after or stage['budget']['steps'])
    started=time.perf_counter();last_checkpoint=started

    def commit(step):
        checkpoint_tick=time.perf_counter()
        runtime.sync();target=folder/f'step-{step:08d}';target.mkdir(exist_ok=True)
        model_cpu=cpu_tree(model.state_dict());optimizer_cpu=cpu_tree(optimizer.state_dict())
        replica=dict(model=state_sha256(model_cpu),optimizer=tree_sha256(optimizer_cpu),sampler=next_batch_hash(stream))
        rng=cpu_tree(runtime.rng());rng['replica']=replica
        atomic_save(rng,target/f'rng-{runtime.rank}.pt')
        runtime.barrier(f'rng-written-{args.stage}-{step}')
        if runtime.rank==0:
            for rank in range(runtime.world):
                peer=torch.load(target/f'rng-{rank}.pt',map_location='cpu',weights_only=False)
                if peer['replica']!=replica:raise ValueError('Replicas diverged in model, optimizer or next batch')
            saved=dict(study=manifest['sha256'],stage=args.stage,world=runtime.world,step=step,tokens=tokens,
                model=model_cpu,optimizer=optimizer_cpu,sampler=cpu_tree(stream.state_dict()),
                history=history,next_batch=next_batch_hash(stream),lineage=lineage)
            if any(value.is_floating_point() and not bool(torch.isfinite(value).all())
                   for value in saved['model'].values()):raise ValueError('Nonfinite checkpoint model')
            atomic_save(saved,target/'state.pt')
            names=['state.pt']+[f'rng-{i}.pt' for i in range(runtime.world)]
            receipt=dict(study=manifest['sha256'],stage=args.stage,world=runtime.world,step=step,
                         files={name:file_sha(target/name) for name in names})
            write_json(target/'COMMIT.json',receipt)
            write_json(folder/'latest.json',dict(folder=target.name,sha256=file_sha(target/'COMMIT.json')))
            retention(folder)
        runtime.barrier(f'committed-{args.stage}-{step}')
        if runtime.rank==0:
            with (folder/'checkpoint-events.jsonl').open('a') as f:
                f.write(json.dumps(dict(step=step,seconds=time.perf_counter()-checkpoint_tick,
                    idle_reason='All TPU replicas pause for synchronous portable checkpoint and replica verification'))+'\n')

    if not restored:commit(0)
    model.train()
    for step in range(completed+1,steps+1):
        tick=time.perf_counter();cpu_x,cpu_y,cpu_bytes=stream.next('cpu')
        count=int((cpu_y!=-100).sum());eos=int((cpu_y==train.eos_id).sum())
        ids=slice(runtime.rank,None,runtime.world)
        x,y=cpu_x[ids].to(runtime.device),cpu_y[ids].to(runtime.device)
        optimizer.zero_grad(set_to_none=True);model.clear_router_bias_load()
        sample_load=step%25==0
        if sample_load:model.start_expert_load()
        with runtime.amp():loss=static_loss(model,x,y)/count
        loss.backward()
        grads=[param.grad for param in model.parameters() if param.grad is not None]
        runtime.sum(grads)
        for block in model.blocks:
            load=block.moe._balance_load
            if load is not None:
                block.moe._balance_load=load.float();runtime.sum([block.moe._balance_load])
        model.update_router_bias()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['run']['grad_clip'],foreach=False)
        global_loss=loss.detach().clone();runtime.sum([global_loss]);runtime.sync()
        number=float(global_loss.cpu());norm_number=float(norm.cpu())
        if not math.isfinite(number) or not math.isfinite(norm_number):raise ValueError('Nonfinite objective/gradient; no update accepted')
        opt_tick=time.perf_counter();optimizer.step();runtime.sync();opt_seconds=time.perf_counter()-opt_tick
        elapsed=time.perf_counter()-tick;completed=step;tokens+=count
        row=dict(step=step,loss=number,tokens=count,eos_targets=eos,content_tokens=count-eos,
                 lr=cfg['optim']['lr']*lr_scale(step,stage['budget']['steps'],cfg['optim']),
                 muon_lr=cfg['optim']['muon_lr']*lr_scale(step,stage['budget']['steps'],cfg['optim']),
                 seconds=elapsed,useful_tokens_per_second=count/elapsed,optimizer_seconds=opt_seconds,
                 optimizer_fraction=opt_seconds/elapsed,global_batch=cfg['run']['batch_size'],chips=runtime.world)
        history.append(row)
        if sample_load:
            values=[]
            for block in model.blocks:
                value=block.moe.expert_load.float();runtime.sum([value]);values.append(value)
                block.moe.expert_load=None
            runtime.sync();row['expert_load']=torch.stack(values).cpu().tolist()
        if step%cfg['run']['eval_every_steps']==0 and step<stage['budget']['steps']:
            row['evaluation']=evaluate_full(model,val,runtime)
        if runtime.rank==0:
            with (folder/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True)
        # Use the SAME frozen step cadence on every rank; wall clocks must not
        # independently decide whether to enter a collective checkpoint.
        cadence=p['tpu_checkpoint_every_steps']
        if step%cadence==0 and step<steps:commit(step)
    if sampler_hash(stream.state_dict())!=sampler_hash(expected_sampler(manifest,args.stage,completed)):
        raise ValueError('Completed sampler position changed')
    if completed==stage['budget']['steps'] and tokens!=stage['budget']['loss_targets']:
        raise ValueError('Frozen token exposure mismatch')
    commit(completed)
    if completed==stage['budget']['steps']:
        # Every replica evaluates its identical reduced model, then master writes.
        # This avoids leaving other ranks in a long collective timeout.
        result=evaluate_full(model,val,runtime)
        if runtime.rank==0:
            pointer=read_json(folder/'latest.json')
            write_json(folder/'evaluation.json',result)
            write_json(folder/'completed.json',dict(study=manifest['sha256'],stage=args.stage,folder=pointer['folder'],
                checkpoint_sha256=pointer['sha256'],quality_result=True,loss_targets=tokens,
                bpb=result['bpb'],evaluation_sha256=file_sha(folder/'evaluation.json')))
            retention(folder,keep=1)
    if runtime.rank==0:
        write_json(folder/'last-segment.json',dict(step=completed,loss_targets=tokens,
            wall_seconds=time.perf_counter()-started,memory=runtime.memory(),quality_result=completed==stage['budget']['steps']))
    runtime.barrier('finished-'+args.stage)


def compare(manifest_path,stage,root,chips):
    manifest=load_frozen(manifest_path);root=Path(root)
    a,af=latest(root/stage,manifest,stage,chips)
    b,bf=latest(root.parent/'replay'/stage,manifest,stage,chips)
    checks={k:tree_sha256(a[k])==tree_sha256(b[k]) for k in ['model','optimizer','sampler','step','tokens','next_batch','lineage']}
    fields=['step','loss','tokens','eos_targets','lr','muon_lr']
    checks['loss_lr_tokens']=[{k:r[k] for k in fields} for r in a['history']]==[{k:r[k] for k in fields} for r in b['history']]
    for rank in range(chips):
        x=torch.load(af/f'rng-{rank}.pt',map_location='cpu',weights_only=False)
        y=torch.load(bf/f'rng-{rank}.pt',map_location='cpu',weights_only=False)
        # NumPy's RNG ndarray needs a primitive/tensor representation for hashing.
        def norm(v):
            v=copy.deepcopy(v);q=v['numpy'];v['numpy']=(q[0],q[1].tolist(),*q[2:]);return v
        checks[f'rng_rank_{rank}']=tree_sha256(norm(x))==tree_sha256(norm(y))
    passed=all(checks.values())
    report=dict(study=manifest['sha256'],stage=stage,passed=passed,checks=checks,
        validation_loss_targets=a['tokens'],extra_replay_loss_targets=b['tokens'],
        scope='Fresh worker processes: stopped prefix, restored continuation, uninterrupted matched prefix. Not an injected SIGKILL.')
    report['seal']=seal(report)
    write_json(root.parent/'qualification'/f'{stage}.json',report)
    if not passed:raise ValueError('TPU resume comparison failed: '+json.dumps(checks))
    print(json.dumps(report,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','run','qualify','compare'])
    parser.add_argument('--backend',choices=['xla','native','cpu-test'],default='xla')
    parser.add_argument('--chips',type=int,choices=[1,8],default=8)
    parser.add_argument('--manifest',type=Path);parser.add_argument('--stage',default='dense-s1234')
    parser.add_argument('--run-root',type=Path);parser.add_argument('--lineage-root',type=Path)
    parser.add_argument('--stop-after',type=int);parser.add_argument('--worker',action='store_true')
    args=parser.parse_args()
    if args.action=='prepare':
        plan=read_json(ROOT/'study-plan.json');plan['study_id']='g5-growth-tpu-v2'
        plan['batch_size']=args.chips;plan['micro_batch_size']=1
        # Keep every experimental model within the brief's 49M–100M range.
        # The 12-layer + 16-expert combination would be 115.7M parameters.
        for candidate in plan['stages']:
            if candidate['id'] in {'depth_terminal','depth_interior','depth_control','experts'}:
                candidate['model']['n_layer']=9
                candidate['model']['attn_pattern']=['G']*9
            if candidate['id']=='depth_terminal':
                candidate['conversion']['layer_map']=[0,1,2,3,3,4,5,6,7]
            elif candidate['id']=='depth_interior':
                candidate['conversion']['layer_map']=[0,1,2,3,4,5,6,7,3]
        plan['protocol']['device']='tpu';plan['checkpoint_readiness']='tpu-state/checkpoint-readiness.json'
        artifacts=Artifacts(ROOT/plan['inputs']['tokenizer'],ROOT/plan['inputs']['byte_table'],expected_tokenizer_sha=P1536_SHA256)
        from week2.kas_v2 import KASCodec
        build_codes(artifacts.bytes,artifacts.lengths,KASCodec(),ROOT/'tpu-state/codes')
        plan['inputs'].update(tpu_input_codes='tpu-state/codes/input.npy',tpu_head_codes='tpu-state/codes/head.npy',
                              tpu_codes_receipt='tpu-state/codes/codes.json')
        plan_path=ROOT/'study-plan-tpu.json';write_json(plan_path,plan)
        output=ROOT/'tpu-state/frozen-v2'
        if (output/'frozen-study.json').exists():
            existing=load_frozen(output/'frozen-study.json')
            if existing['payload']['tpu_environment']!=versions(args.backend) or existing['payload']['tpu_chips']!=args.chips:
                raise ValueError('Existing frozen study uses another TPU environment/topology')
            print('Keeping existing frozen TPU study.');return
        manifest=freeze(plan_path,ROOT,output)
        if any(not 49_000_000<=stage['parameter_count']<=100_000_000 for stage in manifest['payload']['stages']):
            raise ValueError('A prototype exceeds the required 49M–100M range')
        manifest['payload'].update(tpu_environment=versions(args.backend),tpu_chips=args.chips,tpu_checkpoint_every_steps=25)
        for name in ['train_growth_tpu.py','tpu_support.py','tpu_runtime.py']:
            manifest['payload']['code_files'][name]=file_sha(ROOT/name)
        manifest['sha256']=seal(manifest['payload']);write_json(output/'frozen-study.json',manifest)
        if manifest['payload']['launch_blockers']:raise ValueError(manifest['payload']['launch_blockers'])
        print('Frozen TPU study:',manifest['sha256']);return
    if args.action=='compare':compare(args.manifest,args.stage,args.run_root,args.chips);return
    if args.action=='qualify':
        common=[sys.executable,str(Path(__file__).resolve()),'run','--backend',args.backend,'--chips',str(args.chips),
            '--manifest',str(args.manifest),'--stage',args.stage,'--lineage-root',str(args.run_root)]
        proof=Path(args.run_root).parent/'qualification'/f'{args.stage}.json'
        if proof.exists() and read_json(proof).get('passed') is True:
            report=read_json(proof)
            if (report['study']!=load_frozen(args.manifest)['sha256']
                    or report.get('seal')!=seal({k:v for k,v in report.items() if k!='seal'})):
                raise ValueError('Qualification belongs to another study or changed')
            print('Keeping existing passing stage qualification.');return
        for root,stop in [(args.run_root,4),(args.run_root,8),(Path(args.run_root).parent/'replay',8)]:
            subprocess.run([*common,'--run-root',str(root),'--stop-after',str(stop)],check=True,cwd=ROOT)
        compare(args.manifest,args.stage,args.run_root,args.chips);return
    def run_workers():
        if not args.worker and args.backend=='native' and args.chips>1:
            import torch_tpu
            from torch.distributed.run import main as torchrun
            if not hasattr(torch.tpu.distributed,'set_tpu_launch_env'):raise RuntimeError('Installed TorchTPU lacks multi-chip launcher support')
            torch.tpu.distributed.set_tpu_launch_env()
            torchrun(['--standalone','--nproc_per_node',str(args.chips),str(Path(__file__).resolve()),*sys.argv[1:],'--worker'])
        else:launch(worker,args,args.chips,args.backend)
    if args.worker:run_workers()
    else:
        stage_record(load_frozen(args.manifest),args.stage)
        lock_folder=Path(args.run_root)/args.stage;lock_folder.mkdir(parents=True,exist_ok=True)
        with run_lock(lock_folder):run_workers()


if __name__=='__main__':main()
