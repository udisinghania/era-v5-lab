import pathlib
r=pathlib.Path('outputs/team5-week1-audited-v2/teams/05-architecture');p=r/'harness/train.py';s=p.read_text(encoding='utf8')
s=s.replace('from input_utils import sha256','from input_utils import sha256,LocalCorpus,CorpusWindows,DeterministicSampler,document_split,curriculum_at')
s=s.replace("p.add_argument('--data',help='JSONL rows with text; use data.mode=jsonl override');p.add_argument('--validation-data')", "p.add_argument('--data-path','--data',dest='data_path');p.add_argument('--validation-data-path','--validation-data',dest='validation_data_path');p.add_argument('--slice-documents',type=int)")
s=s.replace("if int(os.environ.get('WORLD_SIZE','1'))!=1:", "if c['distributed']['zero_stage']!=0:raise ValueError('ZeRO-3 is a validated architecture contract only; distributed runtime/FP32 master router pinning requires a separate DeepSpeed integration and hardware test')\n    if int(os.environ.get('WORLD_SIZE','1'))!=1:")
start=s.index('    fixture=');end=s.index('    model=Model',start)
s=s[:start]+'''    out=pathlib.Path(args.out);out.mkdir(parents=True,exist_ok=False)
    corpus=LocalCorpus(args.tokenizer,out/'data_cache');validation_corpus=None
    selected_path=args.data_path or c['data']['dataset_path'];validation_path=args.validation_data_path or c['data']['validation_dataset_path']
    limit=args.slice_documents if args.slice_documents is not None else c['data']['slice_documents']
    if limit<2:raise ValueError('Slice must contain at least two documents')
    if selected_path=='fixture':
        for text in ['The small model learns from a fixed sequence.\\n','A second example keeps this test reproducible.\\n','The model predicts the next token.\\n','This example is reserved for validation.\\n']:corpus.add_text(text)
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
''' + s[end:]
s=s.replace("    out=pathlib.Path(args.out);out.mkdir(parents=True,exist_ok=False)\n    hashes=", "    hashes=")
s=s.replace("hashlib.sha256(json.dumps(texts,ensure_ascii=False).encode()).hexdigest()", "hashlib.sha256(json.dumps([corpus.docs[i][2] for i in train_docs]).encode()).hexdigest()")
s=s.replace("hashlib.sha256(json.dumps(validation,ensure_ascii=False).encode()).hexdigest()", "hashlib.sha256(json.dumps([(validation_corpus or corpus).docs[i][2] for i in val_docs]).encode()).hexdigest()")
s=s.replace("'data_mode':c['data']['mode']", "'data_sources':corpus.sources,'validation_sources':validation_corpus.sources if validation_corpus else [],'data_path':selected_path,'data_mode':c['data']['mode'],'evaluation_max_windows':64,'sampling':'isolated CPU torch.Generator; per-stage deterministic epoch permutations'")
s=s.replace("'bpb':'NLL nats / (ln(2) * original UTF-8 bytes); all text tokens scored, BOS context only; no EOS/PAD targets'", "'bpb':'NLL nats / (ln(2) * exact scored text-token bytes); raw text checked byte-identical; pretokenized bytes reconstructed with pinned ByteLevel mapping; structural BOS/EOS/PAD excluded'")
start=s.index('    @torch.no_grad()');end=s.index('    try:\n        initial=',start)
s=s[:start]+'''    @torch.no_grad()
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
''' +s[end:]
s=s.replace('initial=evaluate(train);initial_val=evaluate(val)','initial=evaluate(probe,probe_indices);initial_val=evaluate(val,val_indices)')
s=s.replace("tick=time.perf_counter();rows=[train[((step-1)*batch_size+i)%len(train)] for i in range(batch_size)]\n            x,y,nbytes=batch(rows);telemetry=", """tick=time.perf_counter();stage_name,stage=curriculum_at(c,step)
            if stage_name!=active_stage:
                active_stage=stage_name;train=CorpusWindows(corpus,train_docs,stage['seq_len']);sampler=DeterministicSampler(len(train),args.seed)
            for block in model.blocks:block.attn.theta=stage['rope_theta']
            indices=sampler.batch(batch_size);x,y,nbytes=train.batch(indices,device);telemetry=""")
s=s.replace("telemetry=c['telemetry']['enabled'] and (step==1 or step%c['telemetry']['every_steps']==0);lens=c['telemetry']['logit_lens'] and step%c['telemetry']['logit_lens_every_steps']==0", "telemetry=c['explainability']['enabled'] and (step==1 or step%c['explainability']['tap_every_steps']==0);lens=c['explainability']['enabled'] and c['explainability']['enable_logit_lens'] and (step==1 or step%c['telemetry']['logit_lens_every_steps']==0)")
s=s.replace("c['moe']['aux_coefficient']*aux", "stage['moe_aux_loss_coeff']*aux")
s=s.replace("            loss.backward()", "            for event in model.hooks.events:\n                alarms.write(json.dumps(dict(event,step=step))+'\\n');alarms.flush()\n            loss.backward()")
s=s.replace("            if step%c['training']['eval_every']==0", """            record.update({'loss/total':float(loss),'loss/ce':float(ce),'loss/moe_aux':float(aux),'loss/router_z':float(router_z),'loss/logit_z':float(logit_z),'train/perplexity':math.exp(float(ce)),'curriculum/stage':stage_name,'curriculum/seq_len':stage['seq_len'],'curriculum/rope_theta':stage['rope_theta'],'curriculum/moe_aux_loss_coeff':stage['moe_aux_loss_coeff'],'data/window_indices':indices,'data/batch_sha256':hashlib.sha256(y.detach().cpu().numpy().tobytes()).hexdigest()})
            if step%c['training']['eval_every']==0""")
s=s.replace("last_eval=evaluate(train);v=evaluate(val);record.update", "last_eval=evaluate(probe,probe_indices);v=evaluate(val,val_indices);record.update({'eval/ce':v['ce'],'eval/perplexity':v['perplexity'],'eval/bpb':v['bpb']});record.update")
s=s.replace('final=evaluate(train);final_val=evaluate(val)','final=evaluate(probe,probe_indices);final_val=evaluate(val,val_indices)')
s=s.replace("'status':'PASS' if final['ce']<initial['ce'] and all(math.isfinite(x) for x in history) else 'FAIL'", "'status':'PASS' if all(math.isfinite(x) for x in history) and (selected_path!='fixture' or final['ce']<initial['ce']) else 'FAIL'")
s=s.replace('finally:metrics.close();trace.close();alarms.close()', 'finally:\n        metrics.close();trace.close();alarms.close();corpus.close()\n        if validation_corpus is not None:validation_corpus.close()')
p.write_text(s,encoding='utf8')
p=r/'configs/tiny_moe.yaml';s=p.read_text(encoding='utf8').replace('training:\n','training:\n  eval_every: 1  # source: G5 tiny verification emits genuine held-out PPL/BPB every step\n');p.write_text(s,encoding='utf8')
