import pathlib,shutil,json,sys
src=pathlib.Path('outputs/team5-week1-audited-v3');dst=pathlib.Path('outputs/team5-week1-audited-v3-attention')
shutil.copytree(src/'teams',dst/'teams',ignore=shutil.ignore_patterns('evidence','__pycache__'),dirs_exist_ok=True)
r=dst/'teams/05-architecture';(r/'evidence').mkdir(exist_ok=True)
archive=pathlib.Path('outputs/team5-week1-audited-v3.zip');backup=pathlib.Path('outputs/team5-week1-audited-v3-before-attention.zip')
if archive.exists() and not backup.exists():shutil.copyfile(archive,backup)
p=r/'configs/config_v0.yaml';s=p.read_text(encoding='utf8')
s=s.replace('  norm_position: "pre"','  norm_placement: "pre_norm"').replace('  type: "gqa"','  mechanism: "gqa"').replace('  head_dim: null','  qk_head_dim: null')
s=s.replace('  router_score_function: "softmax"','  scoring_func: "softmax"').replace('routed_intermediate_size:','moe_intermediate_size:').replace('normalize_selected_weights:','norm_topk_prob:')
# Only the MoE output scale becomes the canonical routed scaling field.
start=s.index('moe:\n');end=s.index('output:\n',start);s=s[:start]+s[start:end].replace('  output_scale:','  routed_scaling_factor:')+s[end:]
s=s.replace('  policy: "muon_adamw"','  optimizer_type: "muon_adamw_hybrid"')
import re
for field in ['lr_schedule','decay_shape','min_lr_ratio','checkpoint_every','eval_every','precision']:
 s=re.sub(r'^  '+field+r':.*\n','',s,flags=re.M)
s=s.replace('model:\n','''model:
  d_ff: null  # source: TSAI dense FFN width pending 31 Oct; separate from routed expert width
  ffn_multiple_of: 32  # source: G5 explicit FFN alignment control
  residual_init_scale_mode: "none"  # source: G5 control; depth_scaled applies 1/sqrt(2*num_layers) to residual output matrices
''')
s=s.replace('attention:\n','''attention:
  v_head_dim: null  # source: TSAI independent value-channel geometry pending 31 Oct
  kv_lora_rank: null  # source: G5 MLA rank sizing pending; DeepSeek-V2 https://arxiv.org/abs/2405.04434
  q_lora_rank: null  # source: G5 MLA query bottleneck sizing pending
  qk_nope_head_dim: null  # source: G5 MLA nonrotary QK channels pending
  qk_rope_head_dim: null  # source: G5 MLA shared rotary-key channels pending
  sliding_window_size: null  # source: TSAI/G5 context budget pending; Gemma-3 hybrid inspiration
  global_attn_every_n_layers: 2  # source: G5 tiny local/global interleave control, not copied production ratio
  num_sink_tokens: 0  # source: G5 disabled learned null-KV slots by default; optional trainable per-head sink vectors
  kv_sharing_group_size: 1  # source: G5 no cross-layer KV reuse in control; >1 reuses owner KV within layer groups
  partial_rotary_factor: 1.0  # source: G5 full-RoPE reference; MLA uses its explicit rotary dimension
  rope_scaling:
    type: "none"  # source: G5 supported reference variants none/linear; other methods rejected
    factor: 1.0  # source: G5 linear position interpolation control
    original_max_position_embeddings: null  # source: TSAI context sizing pending
''')
s=s.replace('moe:\n','''moe:
  moe_layer_freq: 1  # source: G5 uniform MoE control; routed once per this many layers after dense prefix
  n_group: 1  # source: G5 expert grouping control; selection-only group filtering
  topk_group: 1  # source: G5 all groups available in default single-group topology
''')
s=s.replace('  enabled: true  # source: User constant valid tokens','  enabled: true  # source: User constant valid tokens')
s=s.replace('data_curriculum:\n','''data_curriculum:
  packing_mode: "document_isolated"  # source: G5 implemented byte-accounted document-isolated windows
  fim_rate: 0.0  # source: G5 disabled FIM until tokenizer marker/data contract is supplied; positive rates explicitly rejected
  stage_rng_seed_stride: 1000  # source: G5 private sampler seed offset per curriculum stage
''')
s=s.replace('distributed:\n','''distributed:
  dp_size: null  # source: G7 production data-parallel topology pending
  ep_size: null  # source: G7 production expert-parallel topology pending
  tp_size: null  # source: G7 production tensor-parallel topology pending
  cp_size: null  # source: G7 production context-parallel topology pending
  activation_checkpointing: false  # source: G5 selective expert-FFN rematerialization control; no controller side effects
''')
s+='''
embeddings_ke2:
  lm_head_mode: "untied_dense"  # source: G5 supported modes untied_dense and factorized_ke2_head; tied_dense requires a real dense embedding table and is rejected for Kronecker
  mtp_num_heads: 0  # source: G5 optional direct future-token auxiliary transforms with shared final vocabulary readout
  mtp_loss_weight: 0.1  # source: G5 experimental auxiliary coefficient; inactive at zero heads
scheduler:
  type: "wsd"  # source: User WSD requirement, coupled to curriculum stage fractions
  min_lr_ratio: 0.1  # source: G5 floor hypothesis
  decay_style: "cosine"  # source: G5 supported cosine/sqrt_1_minus_t annealing
precision:
  param_dtype: "float32"  # source: G5 deterministic reference only; lower precision requires separate implementation/verification
  compute_dtype: "float32"  # source: G5 deterministic reference
  grad_reduce_dtype: "float32"  # source: G5 distributed precision contract, no distributed runtime claimed
  router_dtype: "float32"  # source: Instructor/user router stability contract
  loss_dtype: "float32"  # source: User FP32 logits/loss requirement
  allow_tf32: false  # source: G5 exact same-environment reference
checkpointing:
  save_every_steps: 0  # source: G5 periodic saves disabled by default; stop-after still saves
  keep_last_n: 1  # source: G5 checkpoint retention default
  save_optimizer_state: true  # source: User exact resume contract
  save_rng_and_dataloader_state: true  # source: User exact resume contract
 evaluation_PLACEHOLDER
'''
s=s.replace(' evaluation_PLACEHOLDER','''evaluation:
  eval_every_steps: 5  # source: G5 held-out cadence; tiny overrides to every update
  eval_batches: 32  # source: G5 fixed capped held-out/probe sample
  exclude_aux_loss_from_val: true  # source: User CE-only PPL/BPB validation contract
  compute_token_ppl: true  # source: User required first-class token perplexity
  compute_bpb: true  # source: User exact text-byte accounting contract''')
p.write_text(s,encoding='utf8')
p=r/'configs/tiny_moe.yaml';s=p.read_text(encoding='utf8').replace('  head_dim:','  qk_head_dim:').replace('routed_intermediate_size:','moe_intermediate_size:');s=re.sub(r'^  eval_every:.*\n','',s,flags=re.M)
s=s.replace('model:\n','model:\n  d_ff: 192  # source: G5 tiny dense FFN control\n')
s=s.replace('attention:\n','''attention:
  v_head_dim: 32  # source: G5 default symmetric reference; independent values supported
  kv_lora_rank: 16  # source: G5 tiny MLA latent-KV ablation rank
  q_lora_rank: 16  # source: G5 tiny MLA query bottleneck
  qk_nope_head_dim: 24  # source: G5 MLA content channels; 24+8=32
  qk_rope_head_dim: 8  # source: G5 MLA rotary channels
  sliding_window_size: 16  # source: G5 local attention test window
  rope_scaling:
    original_max_position_embeddings: 64  # source: G5 original tiny context budget
''')
s=s.replace('distributed:\n','''distributed:
  dp_size: 1  # source: G5 single-process runtime
  ep_size: 1  # source: G5 no expert sharding runtime
  tp_size: 1  # source: G5 no tensor sharding runtime
  cp_size: 1  # source: G5 no context sharding runtime
''')
s+='\nevaluation:\n  eval_every_steps: 1  # source: G5 tiny genuine held-out metrics every update\n';p.write_text(s,encoding='utf8')
sys.path.insert(0,str(r/'harness'));from source_audit import audit_text
rows=audit_text((r/'configs/config_v0.yaml').read_text(encoding='utf8'));(r/'harness/schema_fields.json').write_text(json.dumps([row['setting'] for row in rows],indent=2));(r/'harness/pending_size_fields.json').write_text(json.dumps([row['setting'] for row in rows if 'MISSING_VALUE' in row['issues']],indent=2));print(r.resolve())
