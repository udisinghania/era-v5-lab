"""Deterministic single-process reference; fixed fixture is a wiring test, not pretraining."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse, hashlib, json, math, pathlib, random, sys, time
from check_config import ROOT,load_config
from input_utils import sha256

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default=ROOT/'configs/config_v0.yaml');p.add_argument('--override',default=ROOT/'configs/tiny_moe.yaml');p.add_argument('--seed',type=int,default=None);p.add_argument('--tokenizer',required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--out',required=True);p.add_argument('--data',help='JSONL rows with text; use data.mode=jsonl override');p.add_argument('--validation-data');args=p.parse_args()
    c,errors=load_config(args.config,args.override)
    if errors:raise ValueError('\n'.join(errors))
    args.seed=c['training']['seed'] if args.seed is None else args.seed
    c['training']['seed']=args.seed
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
    fixture=['def add(a, b):\n    return a + b\n','यह एक छोटा परीक्षण है।']
    heldout=['def square(x):\n    return x * x\n','आज हम भाषा मॉडल सीखते हैं।']
    def read(path):
        return [json.loads(line)['text'] for line in pathlib.Path(path).read_text(encoding='utf8').splitlines() if line.strip()]
    if c['data']['mode']=='jsonl':
        if not args.data or not args.validation_data:raise ValueError('JSONL mode requires separate --data and --validation-data')
        texts=read(args.data);validation=read(args.validation_data)
    else:
        if args.data or args.validation_data:raise ValueError('Select data.mode=jsonl to use supplied files')
        texts=fixture;validation=heldout
    if set(texts)&set(validation):raise ValueError('Exact train/validation document overlap')
    def prepare(docs):
        result=[]
        for text in docs:
            ids=tok.encode(text,add_special_tokens=False).ids
            if not ids or not text.encode('utf8'):raise ValueError('Empty text')
            if tok.decode(ids,skip_special_tokens=False)!=text:raise ValueError('BPB requires lossless raw UTF-8 roundtrip')
            if set(ids)&{c['tokenizer']['bos_id'],c['tokenizer']['eos_id'],c['tokenizer']['pad_id']}:raise ValueError('Raw documents must not contain reserved BOS/EOS/PAD')
            if len(ids)>c['training']['sequence_length']:raise ValueError('Document exceeds context; no silent truncation or invalid BPB denominator permitted')
            result.append((ids,len(text.encode('utf8'))))
        if not result:raise ValueError('No documents')
        return result
    train=prepare(texts);val=prepare(validation);batch_size=c['training']['batch_size']
    if c['data']['mode']=='fixed_smoke_fixture' and len(train)!=batch_size:raise ValueError('Smoke fixture batch_size must equal fixture size')
    def batch(rows):
        length=max(len(ids) for ids,_ in rows);x=torch.full((len(rows),length),c['tokenizer']['pad_id'],dtype=torch.long,device=device);y=torch.full_like(x,-100)
        for i,(ids,_) in enumerate(rows):
            x[i,:len(ids)]=torch.tensor([c['tokenizer']['bos_id']]+ids[:-1],device=device);y[i,:len(ids)]=torch.tensor(ids,device=device)
        return x,y,sum(n for _,n in rows)
    model=Model(c,args.tokenizer).to(device);opts,groups=build_optimizers(model,c['optimizer'])
    out=pathlib.Path(args.out);out.mkdir(parents=True,exist_ok=False)
    hashes={str(f.relative_to(ROOT)):sha256(f) for f in ROOT.rglob('*') if f.is_file() and f.suffix in ('.py','.yaml','.md','.json') and 'evidence' not in f.parts}
    manifest={'seed':args.seed,'config':c,'source_hashes':hashes,'tokenizer_sha256':sha256(args.tokenizer),'torch':str(torch.__version__),'python':sys.version,'cuda':torch.version.cuda,'device':str(device),'gpu':torch.cuda.get_device_name() if device.type=='cuda' else None,'parameters':sum(p.numel() for p in model.parameters()),'optimizer_groups':groups,'data_mode':c['data']['mode'],'train_text_sha256':hashlib.sha256(json.dumps(texts,ensure_ascii=False).encode()).hexdigest(),'validation_text_sha256':hashlib.sha256(json.dumps(validation,ensure_ascii=False).encode()).hexdigest(),'bpb':'NLL nats / (ln(2) * original UTF-8 bytes); all text tokens scored, BOS context only; no EOS/PAD targets','limitations':['Single process FP32 correctness reference','Dense evaluation of all experts is deliberately slow','Fixed fixture repeated every step is only a wiring/overfit test','No G4 KE2 implementation or midpoint claim']}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    metrics=(out/'metrics.jsonl').open('w',encoding='utf8');trace=(out/'loss.txt').open('w',encoding='utf8');alarms=(out/'alarms.jsonl').open('w',encoding='utf8')
    def alarm(name,step):
        alarms.write(json.dumps({'name':name,'step':step})+'\n');alarms.flush()
    @torch.no_grad()
    def evaluate(rows):
        model.eval();total=0.;tokens=0;bytes_=0
        for start in range(0,len(rows),batch_size):
            x,y,nbytes=batch(rows[start:start+batch_size]);nll,n,*_=model(x,y);total+=float(nll);tokens+=int(n);bytes_+=nbytes
        model.train();return {'ce':total/tokens,'bpb':total/(math.log(2)*bytes_)}
    try:
        initial=evaluate(train);initial_val=evaluate(val)
    except FloatingPointError:
        alarm('alarm/nonfinite_activation',0);metrics.close();trace.close();alarms.close();raise
    last_eval=initial;history=[];start_time=time.perf_counter()
    try:
        for step in range(1,c['training']['steps']+1):
            if device.type=='cuda':torch.cuda.synchronize()
            tick=time.perf_counter();rows=[train[((step-1)*batch_size+i)%len(train)] for i in range(batch_size)]
            x,y,nbytes=batch(rows);telemetry=c['telemetry']['enabled'] and (step==1 or step%c['telemetry']['every_steps']==0);lens=c['telemetry']['logit_lens'] and step%c['telemetry']['logit_lens_every_steps']==0
            for opt in opts:opt.zero_grad(set_to_none=True)
            nll,n,aux,router_z,logit_z,layers=model(x,y,telemetry,lens);ce=nll/n;loss=ce+c['moe']['aux_coefficient']*aux+c['moe']['router_z_coefficient']*router_z+c['output']['logit_z_coefficient']*logit_z
            if not torch.isfinite(loss):alarm('alarm/nonfinite_loss',step);raise FloatingPointError('Nonfinite loss')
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
            if step%c['training']['eval_every']==0 or step==c['training']['steps']:
                last_eval=evaluate(train);v=evaluate(val);record.update({'probe/ce':last_eval['ce'],'probe/bpb':last_eval['bpb'],'validation/ce':v['ce'],'validation/bpb':v['bpb']})
            history.append(float(ce));trace.write(f'{step:06d} {float(ce):.17g}\n');metrics.write(json.dumps(record,sort_keys=True,allow_nan=False)+'\n')
            if step%c['training']['flush_every']==0:trace.flush();metrics.flush()
        final=evaluate(train);final_val=evaluate(val)
        summary={'status':'PASS' if final['ce']<initial['ce'] and all(math.isfinite(x) for x in history) else 'FAIL','initial_probe':initial,'final_probe':final,'initial_validation':initial_val,'final_validation':final_val,'train_first_ce':history[0],'train_last_ce':history[-1],'every_train_step_decreased':all(b<a for a,b in zip(history,history[1:])),'wall_seconds':time.perf_counter()-start_time,'nan_count':0,'note':'No held-out quality claim; compare exact loss.txt across independent runs'}
        (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8');print(json.dumps(summary,indent=2))
        if summary['status']!='PASS':raise RuntimeError('Loss reduction gate failed')
    except FloatingPointError as exc:
        if 'alarm/nonfinite_activation' in str(exc):alarm('alarm/nonfinite_activation',step)
        raise
    finally:metrics.close();trace.close();alarms.close()
if __name__=='__main__':main()
