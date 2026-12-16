import pathlib, shutil, json
root=pathlib.Path('outputs/team5-week1-audited/teams/05-architecture')
for d in ['configs','harness','experiments','tests','evidence']: (root/d).mkdir(parents=True,exist_ok=True)
old=pathlib.Path('outputs/team5-config-playground-v2/harness')
shutil.copytree(old/'vendor',root/'harness/vendor',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
shutil.copy(old/'input_utils.py',root/'harness/input_utils.py')
shutil.copy(old/'optimizers.py',root/'harness/optimizers.py')
shutil.copy('outputs/team5-config-v0-submission/teams/05-architecture/harness/check_config.py',root/'harness/source_audit.py')
settings={
 'meta':{'schema_version':1,'profile':'production_open','target':'Code + Indic'},
 'tokenizer':{'identifier':'theschoolofai/BrahmicTokenizer-131K','sha256':'01d968a7970b029c071b29f060abf6104b66168dedbf2ff3b1a0290a545739fff','vocab_size':131072,'pad_multiple':128,'padded_vocab_size':131072,'bos_id':130725,'eos_id':36,'pad_id':130726},
 'embedding':{'type':'kronecker','implementation':'reference_v1','pos_dim':32,'output_dim':None,'ke2':{'status':'pending_g4','layout':'batch_sequence_hidden','output_dim':None,'adapter':'none'}},
 'model':{'hidden_size':None,'num_layers':None,'norm_eps':1e-6,'norm_gain':True,'residual':'standard'},
 'attention':{'type':'gqa','query_heads':None,'kv_heads':None,'head_dim':None,'rope_theta':1000000.0,'qk_norm':True,'dropout':0.0,'bias':False},
 'moe':{'type':'standard','num_experts':8,'num_experts_per_tok':2,'shared_experts':1,'routed_intermediate_size':None,'shared_intermediate_size':None,'latent_size':None,'normalize_selected_weights':True,'output_scale':1.0,'aux_coefficient':0.01,'router_z_coefficient':0.001,'dropless':True},
 'output':{'tie_embeddings':False,'loss_chunk_tokens':16,'logit_z_coefficient':0.0001},
 'optimizer':{'policy':'muon_adamw','adamw':{'learning_rate':0.0003,'beta1':0.9,'beta2':0.999,'eps':1e-8,'weight_decay':0.01},'muon':{'learning_rate':0.002,'momentum':0.95,'nesterov':True,'ns_steps':5,'eps':1e-7,'weight_decay':0.0},'embedding_weight_decay':0.0},
 'training':{'seed':1234,'steps':30,'sequence_length':None,'batch_size':2,'precision':'fp32','gradient_clip':1.0,'warmup_steps':5,'eval_every':5,'flush_every':10},
 'telemetry':{'enabled':True,'every_steps':10,'logit_lens':False,'logit_lens_every_steps':10},
 'data':{'mode':'fixed_smoke_fixture','bpb_denominator':'raw_utf8_bytes','document_attention':'isolated','loss_normalization':'valid_tokens'}
}
def source(path):
 if path.startswith('tokenizer.'): return 'BrahmicTokenizer-131K pinned local artifact audit; instructor G6 tokenizer clarification'
 if '.ke2.' in path: return 'G4-KE2-spec due 27 Oct; pending, not inferred'
 if path in ['model.hidden_size','model.num_layers','attention.query_heads','attention.kv_heads','attention.head_dim','embedding.output_dim','moe.routed_intermediate_size','moe.shared_intermediate_size','moe.latent_size','training.sequence_length']: return 'TSAI size injection 31 Oct; null is deliberately reported until resolved'
 if path.startswith('optimizer.policy') or path.startswith('model.norm_gain'): return 'Instructor G6 clarification: Muon internal matrices; AdamW embedding/head/norm/bias; retain gains'
 if path=='training.seed': return 'Instructor 31 Oct empty-diff gate, seed 1234'
 if path in ['attention.qk_norm','training.gradient_clip','optimizer.embedding_weight_decay']: return 'Session 15 V5 decisions; current user specification'
 return 'G5 explicit experimental default, 26 Oct; hypothesis rather than TSAI-approved production choice'
def emit(obj,prefix='',level=0):
 out=[]
 for k,v in obj.items():
  p=f'{prefix}.{k}' if prefix else k
  if isinstance(v,dict):out.append(' '*level+k+':');out.extend(emit(v,p,level+2))
  else:out.append(' '*level+k+': '+json.dumps(v)+'  # source: '+source(p))
 return out
(root/'configs/config_v0.yaml').write_text('# Production sizes remain OPEN. Run with --override tiny_moe.yaml for the reference gate.\n'+'\n'.join(emit(settings))+'\n',encoding='utf8')
tiny={'meta':{'profile':'tiny_reference'},'embedding':{'output_dim':96,'ke2':{'status':'reference_only','output_dim':96}},'model':{'hidden_size':96,'num_layers':2},'attention':{'query_heads':3,'kv_heads':1,'head_dim':32},'moe':{'routed_intermediate_size':192,'shared_intermediate_size':192,'latent_size':48},'training':{'sequence_length':64}}
lines=emit(tiny)
lines=[x.split('# source:')[0]+'# source: G5 tiny engineering override; reference KE v1 shape, NOT delivered G4 KE2 or production sizes' if '# source:' in x else x for x in lines]
(root/'configs/tiny_moe.yaml').write_text('\n'.join(lines)+'\n',encoding='utf8')
(root/'requirements.txt').write_text('torch>=2.5\nPyYAML>=6\nnumpy>=1.24\ntokenizers>=0.20\n',encoding='utf8')
print(root.resolve())
