import pathlib,shutil,json,hashlib
B=pathlib.Path.cwd(); R=B/'outputs/team5-architecture-sandbox-2026-10-25'; O=B/'outputs/team5-config-v0-submission'
for d in ['harness','configs','tests','reports','runs']:(R/d).mkdir(exist_ok=True)
def hashes(root):return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
(R/'reports/original_submission_before.json').write_text(json.dumps(hashes(O),indent=2))
S=O/'teams/05-architecture/harness'
shutil.copytree(S/'vendor',R/'harness/vendor');shutil.copy2(S/'data.py',R/'harness/data.py')
s=(S/'common.py').read_text();(R/'harness/input_utils.py').write_text('import hashlib,json,pathlib\n'+s[s.index('def sha256'):]);(R/'harness/common.py').write_text('from input_utils import open_jsonl\n')
refs={
'USER':('User request','This chat, 25 Oct 2026: separate experiment; Brahmic and Kronecker; seed twice.'),
'INSTRUCTOR':('Instructor requirement supplied by user','This chat: seed 1234, sources; final sizes 31 Oct. Does NOT approve sandbox architecture.'),
'TEAM5':('Team 5 engineering hypothesis','New sandbox, 25 Oct 2026; not a V4 recipe or TSAI approval.'),
'LATENT':('NVIDIA paper, 26 Jan 2026','https://arxiv.org/html/2601.18089v1#S3'),
'REV':('Reformer paper, 13 Jan 2020','https://arxiv.org/abs/2001.04451'),
'GQA':('GQA paper, 22 May 2023','https://arxiv.org/abs/2305.13245'),
'GATE':('Gated Attention paper, 10 May 2025','https://arxiv.org/abs/2505.06708'),
'ROPE':('RoFormer paper, 20 Apr 2021','https://arxiv.org/abs/2104.09864'),
'SWITCH':('Switch paper; top-k extension is our hypothesis','https://arxiv.org/abs/2101.03961'),
'TORCH':('Installed PyTorch 2.5.1 source','https://github.com/pytorch/pytorch/blob/v2.5.1/torch/optim/adamw.py'),
'KE':('Supplied reference, not incoming G4 KE2','https://github.com/theschoolofai/kronecker-embeddings'),
'TOKENIZER':('Audited local artifact','D:/github_repos/BrahmicTokenizer-131K/tokenizer.json'),
'DATA':('Audited research dataset; Indic includes CC-BY-NC-4.0','outputs/team5-pilot-data-v0/manifest.json')}
sources={k:dict(authority=v[0],reference=v[1]) for k,v in refs.items()}
for n,pages in [(8,'1-7,29-31,60-62'),(9,'12-15,29-30,58'),(10,'16,37-39'),(11,'17-18,25-29,36'),(12,'13-17'),(13,'59-65'),(14,'6-9,23-24,51-52')]:
 p=pathlib.Path('C:/Users/udisi/Downloads')/(f'session-{n}.pdf' if n<10 else f'session {n}.pdf');sources[f'S{n}']=dict(authority='Course teaching material; not approval of defaults',reference=str(p),pdf_pages=pages,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def item(v,ids,why):return dict(default=v,source=dict(ids=ids.split(),reason=why))
def group(rows):return {k:item(v,ids,why) for k,v,ids,why in rows}
c={'_sources':sources}
c['experiment']=group([('name','tiny_latent_reversible','TEAM5 USER','Separate from submission.'),('as_of','2026-10-25','USER','Research cutoff.'),('status','research_sandbox','TEAM5','Not approved production architecture.')])
c['model']=group([
('embedding','kronecker','USER KE','Only input embedding implementation.'),('embedding_mode','dynamic','KE TEAM5','Avoid full cached codec.'),('token_byte_mapping','exact_bytelevel','TOKENIZER TEAM5','Exact bytes, not lossy single-token decode.'),
('vocab_size',131072,'TOKENIZER','Measured reference artifact; not final TSAI sizing.'),('pos_dim',32,'TOKENIZER KE','Audited max token bytes; not incoming KE2.'),('hidden_size',96,'TEAM5','Cheap smoke-test width.'),('layers',2,'TEAM5','Multi-block test.'),('heads',3,'TEAM5','Head dimension 32.'),('kv_heads',1,'GQA TEAM5','Share K/V across 3 query heads.'),
('experts',4,'LATENT TEAM5','Twice 2-expert full-width control.'),('top_k',2,'LATENT TEAM5','Twice top-1 control; no exact total-cost equivalence claim.'),('intermediate_size',192,'LATENT TEAM5','Keep intermediate width fixed.'),('context_length',64,'TEAM5','Short test, not long-context evaluation.'),
('attention_type','causal_softmax','S8 TEAM5','Reference attention; not GDN/MLA/DSA.'),('position_encoding','rope','S8 ROPE','Rotary Q/K positions.'),('rope_theta',10000.0,'ROPE TEAM5','Untuned reference base.'),('attention_bias',False,'TEAM5','Simple bias-free control.'),('attention_dropout',0.0,'REV TEAM5','Deterministic reconstruction without RNG replay.'),('attention_gate','headwise_sigmoid','GATE TEAM5','One query-dependent sigmoid gate per head after SDPA.'),
('normalization','rmsnorm','S9 TEAM5','Explicit reference normalization.'),('norm_position','pre_norm','S9 TEAM5','Normalize inputs to F/G.'),('norm_eps',1e-5,'TEAM5','Provisional stability setting.'),('expert_activation','swiglu','S9 S14 TEAM5','Gated SiLU experts.'),('mlp_bias',False,'TEAM5','Bias-free expert matrices.'),
('moe_type','latent','LATENT TEAM5','Routed computation at latent width; shared expert at full width.'),('latent_dim',48,'LATENT TEAM5','Half hidden width; toy alpha=2.'),('shared_experts',1,'LATENT TEAM5','One full-width shared expert, fixed across MoE arms.'),('router_type','linear','LATENT S14 TEAM5','Scores from ORIGINAL hidden state, per paper section 3.'),('router_precision','fp32','S14 TEAM5','FP32 reference routing.'),('router_weighting','selected_softmax_probability','LATENT TEAM5','Preserve original selected probabilities; no top-k renormalization.'),('token_dropping',False,'S14 TEAM5','Every valid selected assignment processed; no capacity cap.'),
('residual_type','reversible','S13 REV TEAM5','Two full-width streams: y1=x1+F(x2), y2=x2+G(y1).'),('reversible_backward','reconstruct','S13 REV TEAM5','Save final pair and reconstruct states in custom backward.'),('reversible_merge','mean','TEAM5','Duplicate input, average output streams; experimental composition.'),('output_head_type','dense_linear','S9 TEAM5','Full vocabulary classifier, not factorized output.'),('tie_word_embeddings',False,'S9 KE','Input projection has incompatible shape for direct tying.'),('logit_chunk_tokens',32,'S9 TEAM5','Exact token-axis chunk CE with recomputation checkpointing.'),('init_std',0.02,'TEAM5','Explicit matrix initialization; no inherited recipe.')])
c['training']=group([
('seed',1234,'INSTRUCTOR','Exact reproducibility gate seed.'),('global_batch',4,'TEAM5','Future 1/2/4-rank divisibility.'),('micro_batch',1,'TEAM5','Low-memory control.'),('steps',50,'TEAM5','Engineering proof, not pretraining.'),('optimizer','adamw','S11 TORCH TEAM5','Reference; no superiority claim over Muon.'),('learning_rate',0.0003,'TEAM5','Provisional peak.'),('beta1',0.9,'TORCH','AdamW constructor default.'),('beta2',0.999,'TORCH','AdamW constructor default.'),('eps',1e-8,'TORCH','AdamW constructor default.'),('weight_decay',0.01,'TORCH TEAM5','Reference with explicit groups.'),('weight_decay_exclude',['norm','bias'],'S11','Exclude norms/biases from decay.'),('gradient_clip',0.5,'TEAM5','Log pre-clip norm and clipping.'),('router_aux_coefficient',0.01,'SWITCH S14 TEAM5','Provisional top-k extension of balancing loss.'),('precision','fp32','REV TEAM5','Reconstruction/repro control before mixed precision.'),('schedule','warmup_stable_decay','S11 TEAM5','Short WSD demonstration.'),('warmup_steps',5,'TEAM5','Demonstration, not prescribed fraction.'),('decay_steps',10,'TEAM5','Last 10 updates linearly decay.'),('min_lr_ratio',0.1,'TEAM5','Final rate is 10 percent of peak.'),('eval_every',10,'TEAM5','Five evaluation intervals.'),('eval_windows',32,'TEAM5','Fixed tiny held-out subset.'),('deterministic',True,'INSTRUCTOR TEAM5','Same setup only, not cross-hardware guarantee.'),('attention_backend','math','TEAM5','Reference SDPA kernel.'),('backend','plain','S12 TEAM5','Local 1 GPU; DDP later, no expert parallelism.')])
c['data']=group([('objective','next_token_prediction','S9','Next-token labels.'),('loss_reduction','valid_token_mean','S10','Global valid-target denominator.'),('ignore_index',-100,'S10 TEAM5','Ignore padding.'),('document_bounded',True,'DATA TEAM5','Never cross document boundaries.'),('eos_token_id',36,'TOKENIZER','Pinned artifact.'),('pad_token_id',130726,'TOKENIZER','Pinned artifact.')])
c['logging']=group([('flush_every',10,'INSTRUCTOR TEAM5','G8 requested interval, not G8 integration.'),('gradient_norm',True,'S10 S11','Before clipping.'),('update_weight_ratio',True,'S11 TEAM5','Per parameter: actual update norm / previous weight norm.'),('router_counts',True,'S14','Valid assignments, sum equals k times valid tokens.'),('finite_checks',True,'S10','Fail on nonfinite loss/gradients/parameters.')])
c['tokenizer']=group([('identifier','theschoolofai/BrahmicTokenizer-131K','USER TOKENIZER','Requested tokenizer.'),('sha256','01d968a7970b029c071b29f060abf6104b66168dedf2ff3b1a0290a545739fff','TOKENIZER','Verify against dataset and actual file.')])
def save(n,obj):(R/'configs'/n).write_text(json.dumps(obj,indent=2)+'\n')
save('config.json',c)
b=json.loads(json.dumps(c))
for k,v in [('moe_type','standard'),('latent_dim',96),('experts',2),('top_k',1)]:b['model'][k]=item(v,'TEAM5 LATENT','Full-width MoE proxy control; not exactly matched total parameters/FLOPs.')
b['experiment']['name']=item('tiny_standard_reversible','TEAM5','Isolate MoE structure.');save('control_standard_moe.json',b)
b=json.loads(json.dumps(c));b['model']['reversible_backward']=item('autograd','TEAM5 REV','Same equations with stored-activation autograd.');b['experiment']['name']=item('tiny_latent_stored_activations','TEAM5','Isolate reconstruction backward.');save('control_stored_activations.json',b)
print(R)
