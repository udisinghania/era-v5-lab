import pathlib,shutil,json,sys,yaml
src=pathlib.Path('outputs/team5-week1-audited-v2/teams/05-architecture');r=pathlib.Path('outputs/team5-week1-audited-v3/teams/05-architecture');shutil.copytree(src,r,ignore=shutil.ignore_patterns('evidence','__pycache__'),dirs_exist_ok=True);(r/'evidence').mkdir(exist_ok=True)
p=r/'configs/config_v0.yaml';s=p.read_text(encoding='utf8');s=s.replace('  output_scale: 1.0  # source: G5 explicit Kronecker', '''  ke2_variance_norm: true  # source: User variance guard; per-token output second-moment normalization, not a claimed G4 factor formula
  ke2_embed_scale: 1.0  # source: G5 explicit scale after lookup normalization
  ke2_projection_adapter: "linear_if_needed"  # source: User G4 interface fallback; actual KE2 module pending
  output_scale: 1.0  # source: G5 explicit Kronecker''',1)
s=s.replace('  qk_norm: true', '''  use_qk_norm: true  # source: User RMSNorm Q/K before RoPE requirement; alias must match qk_norm
  attn_logit_softcapping: 0.0  # source: G5 disabled control; positive C applies C*tanh(logits/C)
  qk_norm: true''')
s=s.replace('  num_experts: null', '''  num_shared_experts: null  # source: TSAI production sizes; alias of shared_experts
  first_k_dense_replace: 0  # source: User dense-prefix ablation; zero preserves uniform MoE control
  router_balance_mode: "switch_aux_loss"  # source: User routing alternatives; default preserves reference
  bias_update_rate: 0.001  # source: DeepSeek-V3 inspired selection-only controller hypothesis https://arxiv.org/abs/2412.19437
  train_capacity_factor: 1.25  # source: G5 optional finite capacity; inactive while dropless_moe is true
  eval_capacity_factor: 2.0  # source: G5 optional evaluation capacity; inactive while dropless_moe is true
  dropless_moe: true  # source: User dropless reference requirement; alias must match dropless
  num_experts: null''')
s=s.replace('  tie_embeddings: false','''  tie_word_embeddings: false  # source: User explicit tied/factorized output contract
  projection_type: "untied_dense"  # source: G5 implemented alternatives: untied_dense or factorized_ke
  factorized_chunk_vocab: 2048  # source: G5 bounded byte-codec projection construction chunk
  final_logit_softcapping: 0.0  # source: G5 disabled control; positive cap is experimental
  tie_embeddings: false''')
s=s.replace('  policy: "muon_adamw"','''  router_lr_mult: 1.0  # source: User separate FP32 no-decay router parameter role
  ke2_lr_mult: 1.0  # source: User separate Kronecker parameter role
  ke2_wd: 0.0  # source: User independent Kronecker decay experiment
  mup_enabled: false  # source: User requested transfer hooks; disabled until coordinate/width tests justify use
  mup_base_width: 96  # source: G5 tiny width anchor; not universal production muP base shapes
  mup_attention_scaling: "inverse_head_dim"  # source: muP-inspired attention control https://github.com/microsoft/mup
  mup_output_mult: 1.0  # source: G5 explicit readout multiplier
  policy: "muon_adamw"''')
s=s.replace('  seed: 1234','''  lr_schedule: "wsd"  # source: User coupled warmup/stable/decay requirement
  decay_shape: "cosine"  # source: G5 explicit cosine vs sqrt annealing experiment
  min_lr_ratio: 0.1  # source: G5 nonzero final-rate floor hypothesis
  checkpoint_every: 0  # source: G5 disabled periodic checkpoint default; CLI stop checkpoint always saves
  seed: 1234''')
s=s.replace('data_curriculum:\n  enabled:', '''data_curriculum:
  global_tokens_per_step: null  # source: TSAI/G5 token budget pending; counts VALID target tokens, not padded slots
  enforce_token_batch_invariance: true  # source: User constant valid tokens per optimizer update
  transition_ramp_steps: 2  # source: G5 short reference interpolation; production duration requires measurement
  transition_curve: "cosine"  # source: User smooth cosine/linear transition requirement
  reset_position_ids_on_eos: true  # source: User boundary hygiene; document-isolated batching is stronger than packed leakage control
  intra_document_causal_mask: true  # source: User no cross-document attention requirement
  weighting_mode: "static"  # source: User static vs online_excess_loss hook; not a full DoReMi reproduction
  min_domain_weight: 0.05  # source: G5 floor prevents configured slice starvation
  online_weight_lr: 0.1  # source: G5 exponentiated excess-loss update hypothesis
  domain_labels: ["slice_0"]  # source: G5 arbitrary replaceable slice IDs; no semantic domains required
  reference_losses: [0.0]  # source: G5 explicit per-slice reference; online mode requires meaningful calibrated baselines
  enabled:''')
for name in ['stage_1_warmup','stage_2_main','stage_3_anneal']:
 s=s.replace('  '+name+':','  '+name+':\n    mixture_weights: [1.0]  # source: G5 one-slice control; order matches data_curriculum.domain_labels\n    router_temperature: 1.0  # source: G5 unbiased softmax temperature control')
p.write_text(s,encoding='utf8')
p=r/'configs/tiny_moe.yaml';s=p.read_text(encoding='utf8').replace('moe:\n','moe:\n  num_shared_experts: 1  # source: Instructor G6 tiny benchmark topology\n').replace('data_curriculum:\n','data_curriculum:\n  global_tokens_per_step: 18  # source: G5 fixture has 18 content tokens across its two documents; exact valid-target budget\n');p.write_text(s,encoding='utf8')
sys.path.insert(0,str(r/'harness'));from source_audit import audit_text
base=(r/'configs/config_v0.yaml').read_text(encoding='utf8');rows=audit_text(base)
(r/'harness/schema_fields.json').write_text(json.dumps([v['setting'] for v in rows],indent=2));(r/'harness/pending_size_fields.json').write_text(json.dumps([v['setting'] for v in rows if 'MISSING_VALUE' in v['issues']],indent=2))
print(r.resolve())
