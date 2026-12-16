"""FP32 replicated DDP pilot; torchrun --standalone --nproc_per_node=2.

No AMP, ZeRO, expert/tensor/context parallelism. Exact GLOBAL target budget;
per-rank sampler/RNG state. Audited single-process train.py remains separate.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, contextlib, hashlib, json, math, pathlib, random, sys, time
from datetime import timedelta
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from check_config import ROOT, load_config
from ddp_utils import ShardedMixtureSampler, plan_update
from input_utils import LocalCorpus, CorpusWindows, CurriculumEngine, document_split, sha256
from model import Model, MoE
from optimizers import build_optimizers, WSDScheduler
from train import aggregate_layer_metrics


def tensor_digest(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode()); digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def rng_state(device):
    value = np.random.get_state()
    return dict(python=random.getstate(), numpy=(value[0], torch.tensor(value[1].astype(np.int64)), *value[2:]),
                cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None)


def restore_rng(state, device):
    random.setstate(state['python']); value = state['numpy']
    np.random.set_state((value[0], value[1].numpy().astype(np.uint32), *value[2:]))
    torch.set_rng_state(state['cpu'])
    if device.type == 'cuda': torch.cuda.set_rng_state(state['cuda'], device)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default=ROOT/'configs/config_v0.yaml')
    p.add_argument('--override', default=ROOT/'configs/kaggle_100m.yaml')
    p.add_argument('--tokenizer', default=ROOT/'assets/tokenizer.json')
    p.add_argument('--data-path'); p.add_argument('--validation-data-path')
    p.add_argument('--slice-documents', type=int); p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--device', choices=['cuda','cpu'], default='cuda')
    p.add_argument('--backend', choices=['auto','nccl','gloo'], default='auto')
    p.add_argument('--out', required=True); p.add_argument('--stop-after', type=int); p.add_argument('--resume')
    # File-store arguments support local Windows Gloo verification.
    p.add_argument('--init-method', default='env://')
    p.add_argument('--rank', type=int, default=int(os.environ.get('RANK','0')))
    p.add_argument('--local-rank', type=int, default=int(os.environ.get('LOCAL_RANK','0')))
    p.add_argument('--world-size', type=int, default=int(os.environ.get('WORLD_SIZE','1')))
    a = p.parse_args(); c, errors = load_config(a.config, a.override)
    if errors: raise ValueError('\n'.join(errors))
    c['training']['seed'] = a.seed; world, rank = a.world_size, a.rank; d = c['distributed']
    if world < 1 or not 0 <= rank < world: raise ValueError('Invalid rank/world size')
    if d['dp_size'] != world or d['zero_stage'] != 0 or any(d[k] != 1 for k in ['ep_size','tp_size','cp_size']):
        raise ValueError('Requires dp_size=WORLD_SIZE, zero_stage=0, ep_size=tp_size=cp_size=1')
    if not c['checkpointing']['save_optimizer_state'] or not c['checkpointing']['save_rng_and_dataloader_state']:
        raise ValueError('DDP requires complete checkpoint state')
    if c['data_curriculum']['weighting_mode'] != 'static': raise ValueError('DDP supports static mixing only')
    budget = c['data_curriculum']['global_tokens_per_step']
    if budget < world or budget % world: raise ValueError('Global token budget must divide WORLD_SIZE')
    if sha256(a.tokenizer) != c['tokenizer']['sha256']: raise ValueError('Tokenizer fingerprint mismatch')
    device = torch.device('cuda',a.local_rank) if a.device == 'cuda' else torch.device('cpu')
    if device.type == 'cuda':
        if not torch.cuda.is_available() or a.local_rank >= torch.cuda.device_count(): raise ValueError('CUDA rank unavailable')
        torch.cuda.set_device(device)
    backend = ('nccl' if device.type == 'cuda' else 'gloo') if a.backend == 'auto' else a.backend
    if world > 1:
        print(f'Rank {rank}: initializing {backend} rendezvous',flush=True)
        options = None
        if backend == 'gloo' and os.environ.get('G5_GLOO_LOOPBACK') == '1':
            options = dist.ProcessGroupGloo._Options()
            options._devices = [dist.ProcessGroupGloo.create_device(hostname='127.0.0.1')]
        dist.init_process_group(backend, init_method=a.init_method, rank=rank, world_size=world, timeout=timedelta(minutes=2), pg_options=options)
    def barrier():
        if world > 1: dist.barrier()
    def gather(value):
        if world == 1: return [value]
        result = [None]*world; dist.all_gather_object(result,value); return result
    def reduce(values, op=dist.ReduceOp.SUM):
        result = torch.tensor(values,device=device,dtype=torch.float64)
        if world > 1: dist.all_reduce(result,op=op)
        return result.cpu().tolist()
    corpus = validation_corpus = None; files = {}
    try:
        random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.set_num_threads(1)
        if device.type == 'cuda': torch.cuda.manual_seed_all(a.seed)
        torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        out = pathlib.Path(a.out)
        if rank == 0: out.mkdir(parents=True,exist_ok=False)
        barrier()
        corpus = LocalCorpus(a.tokenizer,out/'data_cache'/f'rank_{rank}')
        corpus.labels=c['data_curriculum']['domain_labels']; corpus.current_slice=corpus.labels[0]
        source=a.data_path or c['data']['dataset_path']; val_source=a.validation_data_path or c['data']['validation_dataset_path']
        limit=a.slice_documents if a.slice_documents is not None else c['data']['slice_documents']
        if limit < 2: raise ValueError('slice-documents must be >=2')
        if source == 'fixture':
            for text in ['The small model learns from a fixed sequence.\n','A second example keeps this test reproducible.\n',
                         'The model predicts the next token.\n','This example is reserved for validation.\n']: corpus.add_text(text)
            corpus.finish(); train_docs,val_docs=[0,1],[2,3]
        else:
            corpus.load(source,limit if c['data']['mode']=='deterministic_slice' else 0); corpus.finish()
            if val_source=='auto_split': train_docs,val_docs=document_split(corpus)
            else:
                validation_corpus=LocalCorpus(a.tokenizer,out/'validation_cache'/f'rank_{rank}')
                validation_corpus.labels=corpus.labels; validation_corpus.current_slice=corpus.labels[0]
                validation_corpus.load(val_source,limit if c['data']['mode']=='deterministic_slice' else 0); validation_corpus.finish()
                train_docs,val_docs=list(range(len(corpus.docs))),list(range(len(validation_corpus.docs)))
                if {v[2] for v in corpus.docs}&{v[2] for v in validation_corpus.docs}: raise ValueError('Exact train/validation overlap')
        model=Model(c,a.tokenizer).to(device); optimizers,groups=build_optimizers(model,c['optimizer'])
        scheduler,engine=WSDScheduler(optimizers,c),CurriculumEngine(c)
        wrapped=DDP(model,device_ids=[a.local_rank] if device.type=='cuda' else None,
                    broadcast_buffers=False,find_unused_parameters=False) if world>1 else model
        hashes={str(f.relative_to(ROOT)).replace('\\','/'):sha256(f) for folder in ['harness','configs']
                for f in (ROOT/folder).rglob('*') if f.is_file() and f.suffix in ('.py','.yaml','.json')}
        manifest=dict(config=c,seed=a.seed,world_size=world,backend=backend,torch=str(torch.__version__),python=sys.version,
                      cuda=torch.version.cuda,device_type=device.type,gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None,
                      source_hashes=hashes,tokenizer_sha256=sha256(a.tokenizer),parameters=sum(p.numel() for p in model.parameters()),
                      optimizer_groups=groups,data_mode=c['data']['mode'],data_sources=corpus.sources,
                      validation_sources=validation_corpus.sources if validation_corpus else [],train_documents=len(train_docs),
                      validation_documents=len(val_docs),train_corpus_content_tokens=sum(corpus.docs[i][1] for i in train_docs),
                      train_text_sha256=hashlib.sha256(json.dumps([corpus.docs[i][2] for i in train_docs]).encode()).hexdigest(),
                      validation_text_sha256=hashlib.sha256(json.dumps([(validation_corpus or corpus).docs[i][2] for i in val_docs]).encode()).hexdigest(),
                      limitations=['FP32 reference; dense all-expert execution','Replicated DDP, no ZeRO/EP',
                                   'G4 KE2 pending','Aux balancing is token-weighted per-rank balancing'])
        identity={key:manifest[key] for key in ['config','seed','world_size','backend','torch','cuda','device_type','gpu',
                                               'source_hashes','tokenizer_sha256','train_text_sha256','validation_text_sha256']}
        if len({json.dumps(v,sort_keys=True) for v in gather(identity)})!=1: raise ValueError('Rank provenance mismatch')
        if rank==0:
            (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
            files={name:(out/name).open('w',encoding='utf8',newline='\n') for name in ['metrics.jsonl','loss.txt','total_loss.txt','alarms.jsonl']}
            print(f'DDP initialized: {world} ranks; {manifest["parameters"]:,} total parameters',flush=True)
        batch_size=c['training']['batch_size']; val=CorpusWindows(validation_corpus or corpus,val_docs,c['training']['sequence_length'])
        val_indices=list(range(min(len(val),c['evaluation']['eval_batches']*batch_size*world)))
        @torch.no_grad()
        def evaluate():
            model.eval(); old_theta=[b.attn.theta for b in model.blocks]
            old_temp=[(m,m.temperature) for m in model.modules() if isinstance(m,MoE)]
            for b in model.blocks: b.attn.theta=c['data_curriculum']['stage_3_anneal']['rope_theta']
            for m,_ in old_temp: m.temperature=c['data_curriculum']['stage_3_anneal']['router_temperature']
            values=[0.,0.,0.]
            try:
                indices=val_indices[rank::world]
                for start in range(0,len(indices),batch_size):
                    x,y,nbytes=val.batch(indices[start:start+batch_size],device); nll,n,*_=model(x,y)
                    values[0]+=float(nll); values[1]+=int(n); values[2]+=nbytes
                nll,tokens,nbytes=reduce(values)
                if not tokens or not nbytes: raise ValueError('Empty validation sample')
                return dict(ce=nll/tokens,perplexity=math.exp(nll/tokens),bpb=nll/(math.log(2)*nbytes),tokens=int(tokens),bytes=int(nbytes))
            finally:
                for block,theta in zip(model.blocks,old_theta): block.attn.theta=theta
                for module,temp in old_temp: module.temperature=temp
                model.train()
        active_stage=None; train=sampler=None; records=[]; start_step=1; initial=None
        def make_sampler(stage):
            windows=CorpusWindows(corpus,train_docs,stage['seq_len']); names=['stage_1_warmup','stage_2_main','stage_3_anneal']
            index=names.index(stage['stage']) if stage['stage'] in names else 0
            return windows,ShardedMixtureSampler(windows,corpus.labels,a.seed+index*c['data_curriculum']['stage_rng_seed_stride'],rank,world)
        if a.resume:
            state=torch.load(a.resume,map_location='cpu',weights_only=True)
            if state['identity']!=identity: raise ValueError('Resume config/code/data/tokenizer/environment/WORLD_SIZE mismatch')
            model.load_state_dict(state['model'],strict=True)
            for opt,saved in zip(optimizers,state['optimizers']): opt.load_state_dict(saved)
            scheduler.load_state_dict(state['scheduler']); engine.load_state_dict(state['curriculum'])
            records,initial=state['records'],state['initial_validation']; active_stage=state['active_stage']
            train,sampler=make_sampler(engine.at(state['step'])); local=state['rank_states'][rank]
            sampler.load_state_dict(local['sampler']); model.hooks.histories=local['probe_histories']; restore_rng(local['rng'],device)
            start_step=state['step']+1
            if rank==0:
                for record in records:
                    files['metrics.jsonl'].write(json.dumps(record,sort_keys=True,allow_nan=False)+'\n')
                    files['loss.txt'].write(f'{record["step"]:06d} {record["loss/ce"]:.17g}\n')
                    files['total_loss.txt'].write(f'{record["step"]:06d} {record["loss/total"]:.17g}\n')
        else: initial=evaluate()
        def save(step):
            rank_states=gather(dict(sampler=sampler.state_dict(),rng=rng_state(device),probe_histories=model.hooks.histories))
            if rank==0:
                state=dict(version=1,identity=identity,manifest=manifest,step=step,model=model.state_dict(),
                           optimizers=[opt.state_dict() for opt in optimizers],scheduler=scheduler.state_dict(),
                           curriculum=engine.state_dict(),active_stage=active_stage,rank_states=rank_states,
                           records=records,initial_validation=initial)
                target=out/f'checkpoint_step_{step:06d}.pt'; temporary=out/'checkpoint.tmp'
                torch.save(state,temporary); os.replace(temporary,target)
                import shutil
                latest=out/'checkpoint_latest.tmp'
                try: os.link(target,latest)
                except OSError: shutil.copyfile(target,latest)
                os.replace(latest,out/'checkpoint.pt')
                for old in sorted(out.glob('checkpoint_step_*.pt'))[:-c['checkpointing']['keep_last_n']]: old.unlink()
            barrier()
        stop=c['training']['steps'] if a.stop_after is None else min(a.stop_after,c['training']['steps'])
        if stop<start_step: raise ValueError('stop-after must include at least one new update')
        clock=time.perf_counter()
        for step in range(start_step,stop+1):
            stage=engine.at(step)
            if stage['stage']!=active_stage: train,sampler=make_sampler(stage); active_stage=stage['stage']
            for block in model.blocks: block.attn.theta=stage['rope_theta']
            for module in model.modules():
                if isinstance(module,MoE): module.temperature=stage['router_temperature']
            batches=plan_update(train,sampler,stage['mixture_weights'],batch_size,budget//world)
            for opt in optimizers: opt.zero_grad(set_to_none=True)
            telemetry=c['explainability']['enabled'] and (step==1 or step%c['explainability']['tap_every_steps']==0)
            lens=c['explainability']['enabled'] and c['explainability']['enable_logit_lens'] and (step==1 or step%c['explainability']['logit_lens_every_steps']==0)
            if device.type=='cuda': torch.cuda.synchronize(device)
            tick=time.perf_counter(); totals=[0.]*8; layer_batches=[]; used=[]; batch_hash=hashlib.sha256()
            for index,(cx,cy,nbytes,indices) in enumerate(batches):
                x,y=cx.to(device),cy.to(device); count=int(cy.ne(-100).sum())
                sync=wrapped.no_sync() if world>1 and index<len(batches)-1 else contextlib.nullcontext()
                with sync:
                    nll,n,aux,rz,lz,layers=wrapped(x,y,telemetry,lens)
                    extra=c['embeddings_ke2']['mtp_loss_weight']*model.mtp_loss+stage['moe_aux_loss_coeff']*aux+c['moe']['router_z_coefficient']*rz+c['output']['logit_z_coefficient']*lz
                    contribution=(nll+extra*count)/budget
                    loss=contribution*world  # DDP averages: recover global sum/global targets.
                    if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
                    loss.backward()
                values=[float(nll.detach()),float(aux.detach())*count,float(rz.detach())*count,float(lz.detach())*count,
                        float(model.mtp_loss.detach())*count,float(contribution.detach()),count,nbytes]
                totals=[a+b for a,b in zip(totals,values)]; layer_batches.append((count,layers)); used.extend(indices)
                batch_hash.update(cy.numpy().tobytes())
                if model.hooks.events: raise FloatingPointError('Activation alarm: '+str(model.hooks.events))
            for name,param in model.named_parameters():
                if param.grad is not None and not torch.isfinite(param.grad).all(): raise FloatingPointError('Nonfinite gradient: '+name)
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),c['training']['gradient_clip'],error_if_nonfinite=True,foreach=False)
            factor=scheduler.apply(step)
            for opt in optimizers: opt.step()
            for module in model.modules():
                if isinstance(module,MoE) and world>1: dist.all_reduce(module.pending_counts)
            model.finish_routing_update()
            for name,param in model.named_parameters():
                if not torch.isfinite(param).all(): raise FloatingPointError('Nonfinite parameter: '+name)
            totals=reduce(totals)
            if int(totals[6])!=budget: raise RuntimeError('Global target budget mismatch')
            engine.step=step; engine.tokens_seen+=budget
            if device.type=='cuda': torch.cuda.synchronize(device)
            elapsed=reduce([time.perf_counter()-tick],dist.ReduceOp.MAX)[0]
            ranks=gather(dict(rank=rank,window_indices=used,batch_sha256=batch_hash.hexdigest(),local_tokens=budget//world,
                              microbatches=len(batches),layers=aggregate_layer_metrics(layer_batches,c['moe']['num_experts_per_tok'])))
            ce=totals[0]/budget
            record={'step':step,'loss/ce':ce,'train/ce_loss':ce,'loss/total':totals[5],'loss/moe_aux':totals[1]/budget,
                    'loss/router_z':totals[2]/budget,'loss/logit_z':totals[3]/budget,'loss/mtp':totals[4]/budget,
                    'train/perplexity':math.exp(ce),'train/bpb':totals[0]/(math.log(2)*totals[7]),
                    'train/valid_tokens':budget,'train/raw_utf8_bytes':int(totals[7]),'curriculum/stage':stage['stage'],
                    'curriculum/seq_len':stage['seq_len'],'curriculum/tokens_per_step':budget,'curriculum/tokens_seen':engine.tokens_seen,
                    'curriculum/transition_progress':stage['transition_progress'],'curriculum/mixture_weights':stage['mixture_weights'],
                    'curriculum/moe_aux_loss_coeff':stage['moe_aux_loss_coeff'],'curriculum/router_temperature':stage['router_temperature'],
                    'curriculum/rope_theta':stage['rope_theta'],'optimizer/wsd_factor':factor,'stability/grad_norm_preclip':float(norm),
                    'distributed/world_size':world,'ranks':ranks,'perf/step_seconds':elapsed,'perf/tokens_per_second':budget/elapsed,
                    'memory/max_allocated_bytes_per_rank':reduce([torch.cuda.max_memory_allocated(device) if device.type=='cuda' else 0],dist.ReduceOp.MAX)[0]}
            if step%c['evaluation']['eval_every_steps']==0 or step==stop:
                v=evaluate(); record.update({'val/ce_loss':v['ce'],'val/perplexity':v['perplexity'],'val/bpb':v['bpb'],
                                             'eval/perplexity':v['perplexity'],'eval/bpb':v['bpb']})
            records.append(record)
            if rank==0:
                files['metrics.jsonl'].write(json.dumps(record,sort_keys=True,allow_nan=False)+'\n')
                files['loss.txt'].write(f'{step:06d} {ce:.17g}\n'); files['total_loss.txt'].write(f'{step:06d} {totals[5]:.17g}\n')
                print(f'step={step} ce={ce:.6f} tokens={budget} tok/s={budget/elapsed:.2f}',flush=True)
                if step%c['training']['flush_every']==0:
                    for stream in files.values(): stream.flush()
            if step==stop or (c['checkpointing']['save_every_steps'] and step%c['checkpointing']['save_every_steps']==0): save(step)
        final=evaluate(); final_hashes=gather(tensor_digest(model))
        if len(set(final_hashes))!=1: raise RuntimeError('DDP rank model states diverged')
        summary=dict(status='PASS' if stop==c['training']['steps'] else 'STOPPED',completed_steps=stop,
                     parameters=manifest['parameters'],world_size=world,initial_validation=initial,final_validation=final,
                     train_first_ce=records[0]['loss/ce'],train_last_ce=records[-1]['loss/ce'],
                     every_train_step_decreased=all(b['loss/ce']<a['loss/ce'] for a,b in zip(records,records[1:])),
                     nan_count=0,rank_models_identical=True,final_model_sha256=final_hashes[0],tokens_seen=engine.tokens_seen,
                     wall_seconds=time.perf_counter()-clock,note='Stability/completion only; real-data step losses may rise')
        if rank==0:
            (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8'); print(json.dumps(summary,indent=2),flush=True)
    except BaseException as exc:
        if rank==0 and 'alarms.jsonl' in files:
            files['alarms.jsonl'].write(json.dumps({'alarm':'run_failed','exception':str(exc)})+'\n'); files['alarms.jsonl'].flush()
        raise
    finally:
        for stream in files.values(): stream.close()
        if corpus is not None: corpus.close()
        if validation_corpus is not None: validation_corpus.close()
        if world>1 and dist.is_initialized(): dist.destroy_process_group()


if __name__=='__main__': main()
