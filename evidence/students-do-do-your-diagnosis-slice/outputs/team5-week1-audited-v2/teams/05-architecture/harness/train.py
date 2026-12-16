"""Deterministic single-process reference; fixed fixture is a wiring test, not pretraining."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse, hashlib, json, math, pathlib, random, sys, time
from check_config import ROOT,load_config
from input_utils import sha256,LocalCorpus,CorpusWindows,DeterministicSampler,document_split,curriculum_at

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default=ROOT/'configs/config_v0.yaml');p.add_argument('--override',default=ROOT/'configs/tiny_moe.yaml');p.add_argument('--seed',type=int,default=None);p.add_argument('--tokenizer',required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--out',required=True);p.add_argument('--data-path','--data',dest='data_path');p.add_argument('--validation-data-path','--validation-data',dest='validation_data_path');p.add_argument('--slice-documents',type=int);args=p.parse_args()
    c,errors=load_config(args.config,args.override)
    if errors:raise ValueError('\n'.join(errors))
    args.seed=c['training']['seed'] if args.seed is None else args.seed
    c['training']['seed']=args.seed
    if c['distributed']['zero_stage']!=0:raise ValueError('ZeRO-3 is a validated architecture contract only; distributed runtime/FP32 master router pinning requires a separate DeepSpeed integration and hardware test')
    if int(os.environ.get('WORLD_SIZE','1'))!=1:raise ValueError('This reference is single-process; DDP requires a separately validated integration')
    if sha256(args.tokenizer)!=c['tokenizer']['sha256']:raise ValueError('Tokenizer fingerprint mismatch')
    import numpy as np
    import torch
    from tokenizers import Tokenizer
    from model import Model
    from optimizers import build_optimizers
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.set_num_threads(1)
    if args.device=='cuda':torch.cuda.manual_seed_all(args.seed)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    device=torch.device(args.device);tok=Tokenizer.from_file(args.tokenizer);tok.no_padding();tok.no_truncation()
    if tok.get_vocab_size()!=c['tokenizer']['vocab_size']:raise ValueError('Vocabulary mismatch')
    out=pathlib.Path(args.out);out.mkdir(parents=True,exist_ok=False)
    corpus=LocalCorpus(args.tokenizer,out/'data_cache');validation_corpus=None
    selected_path=args.data_path or c['data']['dataset_path'];validation_path=args.validation_data_path or c['data']['validation_dataset_path']
    limit=args.slice_documents if args.slice_documents is not None else c['data']['slice_documents']
    if limit<2:raise ValueError('Slice must contain at least two documents')
    if selected_path=='fixture':
        for text in ['The small model learns from a fixed sequence.\n','A second example keeps this test reproducible.\n','The model predicts the next token.\n','This example is reserved for validation.\n']:corpus.add_text(text)
        corpus.finish();train_docs=[0,1];val_docs=[2,3]
    else:
        corpus.load(selected_path,limit if c['data']['mode']=='deterministic_slice' else 0);corpus.finish()
        if validation_path!='auto_split':
            validation_corpus=LocalCorpus(args.tokenizer,out/'validation_cache');validation_corpus.load(validation_path,limit if c['data']['mode']=='deterministic_slice' else 0);validation_corpus.finish()
            train_docs=list(range(len(corpus.docs)));val_docs=list(range(len(validation_corpus.docs)))
            if {d[2] for d in corpus.docs}&{d[2] for d in validation_corpus.docs}:raise ValueError('Exact train/validation document overlap')
        else:train_docs,val_docs=document_split(corpus)
    batch_size=c['training']['batch_size'];fixed_length=c['training']['sequence_length']
    probe=CorpusWindows(corpus,train_docs,fixed_length);val=CorpusWindows(validation_corpus or corpus,val_docs,fixed_length)
    probe_indices=list(range(min(64,len(probe))));val_indices=list(range(min(64,len(val))))
    train=None;sampler=None;active_stage=None
    model=Model(c,args.tokenizer).to(device);opts,groups=build_optimizers(model,c['optimizer'])
    hashes={str(f.relative_to(ROOT)):sha256(f) for f in ROOT.rglob('*') if f.is_file() and f.suffix in ('.py','.yaml','.md','.json') and 'evidence' not in f.parts}
    manifest={'seed':args.seed,'config':c,'source_hashes':hashes,'tokenizer_sha256':sha256(args.tokenizer),'torch':str(torch.__version__),'python':sys.version,'cuda':torch.version.cuda,'device':str(device),'gpu':torch.cuda.get_device_name() if device.type=='cuda' else None,'parameters':sum(p.numel() for p in model.parameters()),'optimizer_groups':groups,'data_sources':corpus.sources,'validation_sources':validation_corpus.sources if validation_corpus else [],'data_path':selected_path,'data_mode':c['data']['mode'],'evaluation_max_windows':64,'sampling':'isolated CPU torch.Generator; per-stage deterministic epoch permutations','train_text_sha256':hashlib.sha256(json.dumps([corpus.docs[i][2] for i in train_docs]).encode()).hexdigest(),'validation_text_sha256':hashlib.sha256(json.dumps([(validation_corpus or corpus).docs[i][2] for i in val_docs]).encode()).hexdigest(),'bpb':'NLL nats / (ln(2) * exact scored text-token bytes); raw text checked byte-identical; pretokenized bytes reconstructed with pinned ByteLevel mapping; structural BOS/EOS/PAD excluded','limitations':['Single process FP32 correctness reference','Dense evaluation of all experts is deliberately slow','Fixed fixture repeated every step is only a wiring/overfit test','No G4 KE2 implementation or midpoint claim']}
    probe_config=c['explainability']['sae_probe']
    manifest['sae_checkpoint_sha256']=sha256(probe_config['weights_path']) if probe_config['enabled'] and probe_config['kind']=='trained_topk' else None
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    metrics=(out/'metrics.jsonl').open('w',encoding='utf8');trace=(out/'loss.txt').open('w',encoding='utf8');alarms=(out/'alarms.jsonl').open('w',encoding='utf8')
    def alarm(name,step):
        alarms.write(json.dumps({'name':name,'step':step})+'\n');alarms.flush()
    @torch.no_grad()
    def evaluate(windows,indices):
        model.eval();total=0.;tokens=0;bytes_=0
        old=[block.attn.theta for block in model.blocks]
        evaluation_theta=c['data_curriculum']['stage_3_anneal']['rope_theta'] if c['data_curriculum']['enabled'] else c['attention']['rope_theta']
        for block in model.blocks:block.attn.theta=evaluation_theta
        try:
            for start in range(0,len(indices),batch_size):
                x,y,nbytes=windows.batch(indices[start:start+batch_size],device);nll,n,*_=model(x,y);total+=float(nll);tokens+=int(n);bytes_+=nbytes
        finally:
            for block,theta in zip(model.blocks,old):block.attn.theta=theta
            model.train()
        return {'ce':total/tokens,'bpb':total/(math.log(2)*bytes_),'perplexity':math.exp(total/tokens)}
    try:
        initial=evaluate(probe,probe_indices);initial_val=evaluate(val,val_indices)
    except FloatingPointError:
        alarm('alarm/nonfinite_activation',0);metrics.close();trace.close();alarms.close();raise
    last_eval=initial;history=[];start_time=time.perf_counter()
    try:
        for step in range(1,c['training']['steps']+1):
            if device.type=='cuda':torch.cuda.synchronize()
            tick=time.perf_counter();stage_name,stage=curriculum_at(c,step)
            if stage_name!=active_stage:
                active_stage=stage_name;train=CorpusWindows(corpus,train_docs,stage['seq_len']);sampler=DeterministicSampler(len(train),args.seed)
            for block in model.blocks:block.attn.theta=stage['rope_theta']
            indices=sampler.batch(batch_size);x,y,nbytes=train.batch(indices,device);telemetry=c['explainability']['enabled'] and (step==1 or step%c['explainability']['tap_every_steps']==0);lens=c['explainability']['enabled'] and c['explainability']['enable_logit_lens'] and (step==1 or step%c['explainability']['logit_lens_every_steps']==0)
            for opt in opts:opt.zero_grad(set_to_none=True)
            nll,n,aux,router_z,logit_z,layers=model(x,y,telemetry,lens);ce=nll/n;loss=ce+stage['moe_aux_loss_coeff']*aux+c['moe']['router_z_coefficient']*router_z+c['output']['logit_z_coefficient']*logit_z
            if not torch.isfinite(loss):alarm('alarm/nonfinite_loss',step);raise FloatingPointError('Nonfinite loss')
            for event in model.hooks.events:
                alarms.write(json.dumps(dict(event,step=step))+'\n');alarms.flush()
            loss.backward()
            for name,param in model.named_parameters():
                if param.grad is not None and not torch.isfinite(param.grad).all():alarm('alarm/nonfinite_gradient',step);raise FloatingPointError('Nonfinite gradient: '+name)
            gradnorm=torch.nn.utils.clip_grad_norm_(model.parameters(),c['training']['gradient_clip'],error_if_nonfinite=True,foreach=False)
            factor=min(1.,step/max(1,c['training']['warmup_steps']))
            for opt in opts:
                for group in opt.param_groups:group['lr']=group['peak_lr']*factor
                opt.step()
            for param in model.parameters():
                if not torch.isfinite(param).all():alarm('alarm/nonfinite_parameter',step);raise FloatingPointError('Nonfinite parameter')
            if device.type=='cuda':torch.cuda.synchronize()
            elapsed=time.perf_counter()-tick
            record={'step':step,'train/ce':float(ce),'train/total_loss':float(loss),'train/moe_aux_loss':float(aux),'train/router_z_loss':float(router_z),'train/logit_z_loss':float(logit_z),'train/token_perplexity':math.exp(float(ce)),'train/bpb':float(nll)/(math.log(2)*nbytes),'train/valid_tokens':int(n),'train/raw_utf8_bytes':nbytes,'stability/grad_norm_preclip':float(gradnorm),'stability/clipped':float(gradnorm)>c['training']['gradient_clip'],'perf/step_seconds':elapsed,'perf/tokens_per_second':int(n)/elapsed,'layers':layers,'optimizer/adamw_lr':c['optimizer']['adamw']['learning_rate']*factor,'optimizer/muon_lr':c['optimizer']['muon']['learning_rate']*factor if c['optimizer']['policy']=='muon_adamw' else 0.0}
            record.update({'loss/total':float(loss),'loss/ce':float(ce),'loss/moe_aux':float(aux),'loss/router_z':float(router_z),'loss/logit_z':float(logit_z),'train/perplexity':math.exp(float(ce)),'curriculum/stage':stage_name,'curriculum/seq_len':stage['seq_len'],'curriculum/rope_theta':stage['rope_theta'],'curriculum/moe_aux_loss_coeff':stage['moe_aux_loss_coeff'],'data/window_indices':indices,'data/batch_sha256':hashlib.sha256(y.detach().cpu().numpy().tobytes()).hexdigest()})
            if step%c['training']['eval_every']==0 or step==c['training']['steps']:
                last_eval=evaluate(probe,probe_indices);v=evaluate(val,val_indices);record.update({'eval/ce':v['ce'],'eval/perplexity':v['perplexity'],'eval/bpb':v['bpb']});record.update({'probe/ce':last_eval['ce'],'probe/bpb':last_eval['bpb'],'validation/ce':v['ce'],'validation/bpb':v['bpb']})
            history.append(float(ce));trace.write(f'{step:06d} {float(ce):.17g}\n');metrics.write(json.dumps(record,sort_keys=True,allow_nan=False)+'\n')
            if step%c['training']['flush_every']==0:trace.flush();metrics.flush()
        final=evaluate(probe,probe_indices);final_val=evaluate(val,val_indices)
        summary={'status':'PASS' if all(math.isfinite(x) for x in history) and (selected_path!='fixture' or final['ce']<initial['ce']) else 'FAIL','initial_probe':initial,'final_probe':final,'initial_validation':initial_val,'final_validation':final_val,'train_first_ce':history[0],'train_last_ce':history[-1],'every_train_step_decreased':all(b<a for a,b in zip(history,history[1:])),'wall_seconds':time.perf_counter()-start_time,'nan_count':0,'note':'No held-out quality claim; compare exact loss.txt across independent runs'}
        (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8');print(json.dumps(summary,indent=2))
        if summary['status']!='PASS':raise RuntimeError('Loss reduction gate failed')
    except FloatingPointError as exc:
        if 'alarm/nonfinite_activation' in str(exc):alarm('alarm/nonfinite_activation',step)
        raise
    finally:
        metrics.close();trace.close();alarms.close();corpus.close()
        if validation_corpus is not None:validation_corpus.close()
if __name__=='__main__':main()
