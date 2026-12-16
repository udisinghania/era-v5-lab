from pathlib import Path
import yaml,json
ROOT=Path('outputs/g5-nov1-deliverables');T=ROOT/'teams/05-architecture'
for d in ['configs/week2/profiles','configs/week2/arms','docs','experiments','harness','tests','results/nov1_pack']:(T/d).mkdir(parents=True,exist_ok=True)
S='TSAI G5 Week-2 task note supplied 31 Oct 2026'
P='G5 draft proposal 31 Oct 2026; requires lead/TSAI approval, not a measured optimum'
G4='G4 output_shape.md draft 27 Oct, inspected snapshot de291475; requires tokenizer-v0 recheck'
def write_yaml(path,data,source=P):
 def emit(obj,depth=0):
  lines=[]
  for k,v in obj.items():
   pad='  '*depth
   if isinstance(v,dict) and v:lines.append(f'{pad}{k}:  # source: {source}');lines+=emit(v,depth+1)
   else:
    text=yaml.safe_dump(v,default_flow_style=True,allow_unicode=True,width=10000).strip()
    if text.endswith('\n...'):text=text[:-4]
    lines.append(f'{pad}{k}: {text}  # source: {source}')
  return lines
 path.write_text('\n'.join(emit(data))+'\n',encoding='utf8')
common={
'meta':{'schema_version':'g5-week2-plan-1','status':'draft_for_review','runnable':False},
'contracts':{'tokenizer_v0_approved':False,'g4_table_verified':False,'head_tying_approved':False,'shared_harness_ready':False,'holdout_decontaminated':False,'g8_logger_integrated':False},
'run':{'seed':1234,'device':'cuda','max_wall_hours':3.0,'max_devices':1},
'tokenizer':{'version':'v0','vocab_size':131072,'artifact_path':None,'sha256':None,'special_ids_manifest':None},
'embedding':{'type':'g4_ke2','byte_table_path':None,'byte_table_sha256':None,'char_dim':256,'pos_dim':32,'raw_codec_dim':8192,'normalization':'g4_reference_unchanged','projection_bias':False},
'model':{'activation':'swiglu','norm':'rmsnorm','norm_eps':1e-6,'tie_word_embeddings':True,'mtp_enabled':False},
'attention':{'mechanism':'gqa','position_method':'rope','rope_theta':10000.0,'qk_head_dim':64,'v_head_dim':64,'layer_pattern':'all_global','sliding_window_size':0,'global_every_n_layers':1},
'moe':{'top_k':2,'num_shared_experts':1,'placement':'every_layer','scoring':'softmax','renormalize_topk':True,'dispatch':'dropless_reference','aux_loss_coeff':0.01,'router_z_loss_coeff':0.001,'router_dtype':'fp32'},
'head':{'mode':'tied_dense_reference','tying_contract':'PENDING_G4_G5_APPROVAL','ke2_head_contract':None},
'optimizer':{'type':'adamw','peak_lr':0.00031622776601683794,'betas':[0.9,0.95],'eps':1e-8,'weight_decay':0.1,'grad_clip':1.0,'hybrid_group_contract':'Muon eligible internal 2D matrices; AdamW embedding/head/norm/bias; router assignment pending approval'},
'scheduler':{'type':'warmup_cosine','warmup_fraction':0.1,'min_lr_ratio':0.1},
'data':{'train_manifest':None,'token_order_seed':1234,'packing':'document_boundary_aware','padding_excluded_from_loss':True,'fim_rate':0.0},
'precision':{'compute_dtype':'fp32','router_dtype':'fp32','loss_dtype':'fp32','allow_tf32':False},
'evaluation':{'heldout_manifest':None,'heldout_sha256':None,'g9_fingerprint_set_id':None,'g9_zero_matches_report':None,'metric':'val/bpb','aggregation':'sum_nll_nats_div_ln2_div_scored_utf8_bytes','exclude_auxiliary_losses':True,'boundary_policy':'PENDING_DATA_OWNER_APPROVAL','eval_every_steps':128,'eval_at_start_and_end':True},
'logging':{'contract':'PENDING_G8_CONFIRMATION','metrics':['train/ce_loss','loss/total','val/bpb','val/nll_nats','val/utf8_bytes','perf/step_ms','memory/peak_allocated_bytes'],'flush_every_steps':10},
'checkpointing':{'save_every_steps':256,'save_optimizer_rng_and_loader':True},
'budget':{'global_input_tokens_per_step':8192,'training_input_tokens':8388608,'step_count':1024,'micro_batch_size':1,'world_size':1}}
write_yaml(T/'configs/week2/common.yaml',common)
profiles={}
for name,width,layers,heads,kv,experts,ffn,seq,total in [('T1',256,6,4,2,8,512,1024,56000000),('T2',512,8,8,2,16,768,2048,233000000),('T3',640,10,10,2,16,896,2048,386000000)]:
 profile={'profile':name,'model':{'d_model':width,'n_layers':layers},'attention':{'n_heads':heads,'n_kv_heads':kv},'moe':{'num_routed_experts':experts,'expert_ffn_size':ffn},'data':{'seq_len':seq},'parameter_accounting':{'instructor_approx_total':total,'actual_total':None,'status':'report_actual_do_not_resize_to_match_label'}}
 profiles[name]=profile;write_yaml(T/f'configs/week2/profiles/{name.lower()}.yaml',profile,S)
arms=[]
def arm(id,exp,profile,overrides,seeds,hours,hypothesis,primary='val/bpb',blocked=None):
 file=f'configs/week2/arms/{id.lower().replace("-","_")}.yaml'
 obj={'arm_id':id,'experiment':exp,'profile':profile,'seeds':seeds,'max_wall_hours_per_seed':hours,'max_devices':1,'hypothesis':hypothesis,'primary_metric':primary,'readiness':'blocked_pending_shared_contracts','additional_blocker':blocked,'overrides':overrides}
 write_yaml(T/file,obj);arms.append({'id':id,'file':file,'experiment':exp,'profile':profile,'seeds':seeds,'max_wall_hours_per_seed':hours})
for i,lr in enumerate([10**(-4+j/4) for j in range(5)],1):
 arm(f'EXP1-LR{i}','EXP-1','T1',{'optimizer':{'peak_lr':lr},'budget':{'training_input_tokens':2097152,'step_count':256},'evaluation':{'eval_every_steps':64}},[1234],0.5,'Select a stable peak LR before T2 ablations.')
arm('T2-BASE','BASELINE','T2',{},[1234,5678],3.0,'Common T2 baseline shared across eligible comparisons.')
arm('EXP2-MUON','EXP-2','T2',{'optimizer':{'type':'muon_adamw_hybrid'}},[1234,5678],3.0,'Hybrid Muon/AdamW improves held-out BPB or resource cost.','val/bpb','Agree supported Muon implementation, its LR convention and router parameter ownership; shared AdamW LR is not assumed to be a tuned Muon LR.')
arm('EXP3-E8','EXP-3','T2',{'moe':{'num_routed_experts':8}},[1234,5678],3.0,'Eight routed experts offer a better resource-quality trade-off than sixteen.')
arm('EXP3-NOSHARED','EXP-3','T2',{'moe':{'num_shared_experts':0}},[1234,5678],3.0,'An always-active shared expert improves BPB enough to justify its cost.')
arm('ATTN-W512','ATTENTION','T2',{'attention':{'layer_pattern':'local_local_local_global','sliding_window_size':512,'global_every_n_layers':4}},[1234,5678],3.0,'Local/global attention reduces cost without material BPB regression.')
arm('ATTN-W1024','ATTENTION','T2',{'attention':{'layer_pattern':'local_local_local_global','sliding_window_size':1024,'global_every_n_layers':4}},[1234,5678],3.0,'A wider local window preserves quality better than 512.')
arm('EXP5-KE2','EXP-5','T2',{'head':{'mode':'g4_ke2_candidate','ke2_head_contract':None}},[1234,5678],3.0,'A G4-approved structured output head improves quality or resource use.','val/bpb','No head equation or tying definition approved: config is not an implementation.')
arm('T3-CONFIRM','CONFIRMATION','T3',{},[1234,5678],3.0,'Confirm one selected winner against a matched T3 control.','val/bpb','Two arms (control and winner) required; winner diff pending. This file is a template, not a complete confirmation experiment.')
manifest={'schema':'g5-week2-plan-1','common':'configs/week2/common.yaml','profiles':{k:f'configs/week2/profiles/{k.lower()}.yaml' for k in profiles},'arms':arms,'status':'draft_not_executable_on_week1_trainer'}
(T/'configs/week2/manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
print('Created',len(arms),'arm templates and 3 profiles')
