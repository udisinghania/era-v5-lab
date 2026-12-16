import pathlib
r=pathlib.Path('outputs/team5-week1-audited-v3-attention/teams/05-architecture')
p=r/'harness/model.py';s=p.read_text(encoding='utf8').replace("Expert(c['model']['hidden_size'],c['moe']['routed_intermediate_size'])", "Expert(c['model']['hidden_size'],c['model']['d_ff'],c['distributed']['activation_checkpointing'])")
s=s.replace("self.head=nn.Linear(d,c['tokenizer']['padded_vocab_size'],bias=False) if c['output']['projection_type']=='untied_dense' else None", "self.head=nn.Linear(d,c['tokenizer']['padded_vocab_size'],bias=False) if c['embeddings_ke2']['lm_head_mode']=='untied_dense' else None;self.mtp_heads=nn.ModuleList([nn.Linear(d,d,bias=False) for _ in range(c['embeddings_ke2']['mtp_num_heads'])]);self.mtp_loss=None")
s=s.replace('nn.init.normal_(param,std=0.02*scale)', "nn.init.normal_(param,std=0.02*scale)\n                if c['model']['residual_init_scale_mode']=='depth_scaled' and (name.endswith('attn.out.weight') or name.endswith('.down.weight')):param.data.mul_(1/math.sqrt(2*c['model']['num_layers']))")
s=s.replace('        nll,z=self.losses(self.norm(x).flatten(0,1),labels.flatten());n=valid.sum()', '''        self.mtp_loss=x.sum()*0
        for horizon,transform in enumerate(self.mtp_heads,1):
            targets=torch.full_like(labels,-100)
            if horizon<labels.shape[1]:
                shifted=labels[:,horizon:];same=document_ids[:,:-horizon].eq(document_ids[:,horizon:]);targets[:,:-horizon]=shifted.masked_fill(~same,-100)
            targets=targets.masked_fill(~valid,-100)
            auxiliary,_=self.losses(self.norm(transform(x)).flatten(0,1),targets.flatten());self.mtp_loss=self.mtp_loss+auxiliary/targets.ne(-100).sum().clamp_min(1)
        if len(self.mtp_heads):self.mtp_loss=self.mtp_loss/len(self.mtp_heads)
        nll,z=self.losses(self.norm(x).flatten(0,1),labels.flatten());n=valid.sum()''')
s=s.replace("stats['attn/is_local']=self.local", "stats['attn/is_local']=self.local;stats['attn/effective_kv_heads']=self.kv;stats['attn/context_extension_ratio']=float((position_ids.max()+1)/a['rope_scaling']['original_max_position_embeddings'])")
p.write_text(s,encoding='utf8')
p=r/'harness/optimizers.py';s=p.read_text(encoding='utf8').replace("c['policy']=='muon_adamw'", "c['optimizer_type']=='muon_adamw_hybrid'")
s=s.replace("not name.startswith('head.') and c['optimizer_type']", "not name.startswith('head.') and 'sink_' not in name and c['optimizer_type']")
s=s.replace("if t['lr_schedule']=='constant'", "if c['scheduler']['type']=='constant'").replace("t['decay_shape']=='cosine'", "c['scheduler']['decay_style']=='cosine'").replace("t['min_lr_ratio']", "c['scheduler']['min_lr_ratio']")
p.write_text(s,encoding='utf8')
p=r/'harness/train.py';s=p.read_text(encoding='utf8').replace("if int(os.environ.get('WORLD_SIZE','1'))!=1", "if any(c['distributed'][key]!=1 for key in ['dp_size','ep_size','tp_size','cp_size']):raise ValueError('4D parallelism is a schema contract; this runtime requires every size equal to one')\n if int(os.environ.get('WORLD_SIZE','1'))!=1")
s=s.replace("torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False", "torch.backends.cuda.matmul.allow_tf32=c['precision']['allow_tf32'];torch.backends.cudnn.allow_tf32=c['precision']['allow_tf32']")
s=s.replace('probe_indices=list(range(min(64,len(probe))));val_indices=list(range(min(64,len(val))))', "probe_indices=list(range(min(c['evaluation']['eval_batches']*batch_size,len(probe))));val_indices=list(range(min(c['evaluation']['eval_batches']*batch_size,len(val))))")
s=s.replace("sampler=MixtureSampler(train,corpus.labels,args.seed)", "sampler=MixtureSampler(train,corpus.labels,args.seed+(['stage_1_warmup','stage_2_main','stage_3_anneal'].index(stage['stage']) if stage['stage']!='disabled' else 0)*c['data_curriculum']['stage_rng_seed_stride'])")
s=s.replace("loss=nll/budget+(stage", "loss=nll/budget+(c['embeddings_ke2']['mtp_loss_weight']*model.mtp_loss+stage")
s=s.replace("totals=[0.]*5", "totals=[0.]*6").replace("totals[4]+=float(loss.detach());seen", "totals[4]+=float(loss.detach());totals[5]+=float(model.mtp_loss.detach())*count;seen")
s=s.replace("'loss/logit_z':lz", "'loss/logit_z':lz,'loss/mtp':totals[5]/seen")
s=s.replace("c['optimizer']['policy']=='muon_adamw'", "c['optimizer']['optimizer_type']=='muon_adamw_hybrid'")
s=s.replace("c['training']['eval_every']", "c['evaluation']['eval_every_steps']").replace("c['training']['checkpoint_every']", "c['checkpointing']['save_every_steps']")
s=s.replace("   for key in ['config'", "   if not state.get('resume_capable',False):raise ValueError('Checkpoint is an export without complete optimizer/RNG/dataloader state')\n   for key in ['config'")
s=s.replace("temporary=out/'checkpoint.tmp';torch.save(state,temporary);os.replace(temporary,out/'checkpoint.pt')", """state['resume_capable']=c['checkpointing']['save_optimizer_state'] and c['checkpointing']['save_rng_and_dataloader_state']
   if not c['checkpointing']['save_optimizer_state']:state.pop('optimizers')
   if not c['checkpointing']['save_rng_and_dataloader_state']:
    for key in ['python_rng','numpy_rng','cpu_rng','cuda_rng','sampler']:state.pop(key)
   temporary=out/'checkpoint.tmp';target=out/f'checkpoint_step_{step:06d}.pt';torch.save(state,temporary);os.replace(temporary,target)
   latest=out/'checkpoint_latest.tmp'
   try:os.link(target,latest)
   except OSError:
    import shutil
    shutil.copyfile(target,latest)
   os.replace(latest,out/'checkpoint.pt')
   older=sorted(out.glob('checkpoint_step_*.pt'))[:-c['checkpointing']['keep_last_n']]
   for path in older:
    if path.parent.resolve()!=out.resolve():raise ValueError('Checkpoint retention path escaped output directory')
    path.unlink()""")
p.write_text(s,encoding='utf8')
