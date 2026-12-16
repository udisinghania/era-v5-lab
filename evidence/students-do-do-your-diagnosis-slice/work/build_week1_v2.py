import pathlib,shutil,json,sys
src=pathlib.Path('outputs/team5-week1-audited/teams/05-architecture');r=pathlib.Path('outputs/team5-week1-audited-v2/teams/05-architecture')
shutil.copytree(src,r,ignore=shutil.ignore_patterns('evidence','__pycache__'),dirs_exist_ok=True);(r/'evidence').mkdir(exist_ok=True)
p=r/'configs/config_v0.yaml';s=p.read_text(encoding='utf8');s=s.replace('target: "Code + Indic"','target: "general_purpose"');s=s.replace('mode: "fixed_smoke_fixture"','mode: "deterministic_slice"');s=s.replace('bpb_denominator: "raw_utf8_bytes"','bpb_denominator: "exact_scored_token_bytes"')
s+='''
distributed:
  zero_stage: null  # source: G5 production ZeRO contract; target decided after measured G6/G7 integration
  moe_sharding_strategy: "expert_data_parallel"  # source: Current user requested distributed architecture contract
  zero3_shard_dense_params: true  # source: Current user ZeRO-3 dense parameter contract
  keep_router_in_fp32_under_zero: true  # source: Current user stability requirement; router scores remain FP32
  stage3_param_persistence_threshold: null  # source: G5/G7 production size and memory tuning pending
  reduce_bucket_size_elements: null  # source: G5/G7 production size and memory tuning pending; unit elements
  stage3_prefetch_bucket_size_elements: null  # source: G5/G7 production size and memory tuning pending; unit elements
  overlap_comm: false  # source: G5 deterministic reference default; measure overlap separately
data_curriculum:
  enabled: true  # source: Current user requested domain-agnostic three-stage curriculum
  stage_1_warmup:
    step_fraction: 0.1  # source: G5 provisional schedule, not TSAI-approved recipe
    seq_len: null  # source: TSAI production sizes due 31 Oct
    rope_theta: 10000.0  # source: G5 schedule hypothesis; must be validated on fixed evaluation contexts
    moe_aux_loss_coeff: 0.03  # source: G5 initial routing-balancing hypothesis
  stage_2_main:
    step_fraction: 0.7  # source: G5 provisional schedule
    seq_len: null  # source: TSAI production sizes due 31 Oct
    rope_theta: 100000.0  # source: G5 schedule hypothesis
    moe_aux_loss_coeff: 0.01  # source: G5 main-stage balancing hypothesis
  stage_3_anneal:
    step_fraction: 0.2  # source: G5 provisional schedule
    seq_len: null  # source: TSAI production sizes due 31 Oct
    rope_theta: 1000000.0  # source: G5 schedule hypothesis; high theta is not proof of long-context capability
    moe_aux_loss_coeff: 0.001  # source: G5 annealed balancing hypothesis
explainability:
  enabled: true  # source: Current user native XAI contract
  track_perplexity_and_bpb: true  # source: Current user first-class exact CE-derived metrics requirement
  track_residual_cosine_sim: true  # source: Current user residual input-output diagnostic
  track_attention_entropy: true  # source: Current user per-head Shannon entropy diagnostic
  track_moe_router_metrics: true  # source: Current user expert utilization and router stability diagnostics
  enable_logit_lens: true  # source: Current user intermediate final-norm/head readout requirement
  sae_tap_points: ["resid_mid", "mlp_out", "moe_router_logits"]  # source: Current user native detached activation interface
  tap_every_steps: 10  # source: G5 overhead-limited native hook cadence
  sae_probe:
    enabled: false  # source: G5 no invented trained SAE; probe must be deliberately enabled
    kind: "random_topk_reference"  # source: G5 optional untrained diagnostic baseline, not learned interpretable features
    weights_path: "none"  # source: G5 optional trained Top-K SAE checkpoint; none means no external artifact
    feature_count: 64  # source: G5 low-cost reference probe width
    top_k: 8  # source: G5 optional sparse reconstruction diagnostic
    dead_feature_window: 100  # source: G5 provisional per-tap observation window, not training-step count
    dead_feature_fraction_threshold: 0.95  # source: G5 provisional alarm bar requiring calibration
'''
s=s.replace('  mode: "deterministic_slice"','''  dataset_path: "fixture"  # source: G5 portable default; --data-path overrides without hardcoded domains
  validation_dataset_path: "auto_split"  # source: G5 document-hash split unless explicit held-out path provided
  slice_documents: 64  # source: G5 bounded deterministic quick-verification slice; full mode uses every document
  mode: "deterministic_slice"''');p.write_text(s,encoding='utf8')
p=r/'configs/tiny_moe.yaml';s=p.read_text(encoding='utf8');s+='''
distributed:
  zero_stage: 0  # source: G5 single-process tiny deterministic reference
  stage3_param_persistence_threshold: 0  # source: G5 concrete disabled-stage reference value; elements
  reduce_bucket_size_elements: 100000  # source: G5 concrete tiny contract value, inactive at stage 0
  stage3_prefetch_bucket_size_elements: 100000  # source: G5 concrete tiny contract value, inactive at stage 0
  overlap_comm: false  # source: G5 disable overlap for bitwise reference
 data_curriculum_PLACEHOLDER
''';s=s.replace(' data_curriculum_PLACEHOLDER','''data_curriculum:
  stage_1_warmup:
    seq_len: 64  # source: G5 short deterministic control; production schedule remains open
    rope_theta: 1000000.0  # source: G5 fixed-theta control isolates reproducibility
    moe_aux_loss_coeff: 0.01  # source: G5 tiny routing coefficient
  stage_2_main:
    seq_len: 64  # source: G5 short deterministic control
    rope_theta: 1000000.0  # source: G5 fixed-theta control
    moe_aux_loss_coeff: 0.005  # source: G5 tiny coefficient annealing hypothesis
  stage_3_anneal:
    seq_len: 64  # source: G5 short deterministic control
    rope_theta: 1000000.0  # source: G5 fixed-theta control
    moe_aux_loss_coeff: 0.001  # source: G5 tiny coefficient annealing hypothesis''');p.write_text(s,encoding='utf8')
sys.path.insert(0,str(r/'harness'));from source_audit import audit_text
(r/'harness/schema_fields.json').write_text(json.dumps([v['setting'] for v in audit_text((r/'configs/config_v0.yaml').read_text(encoding='utf8'))],indent=2))
print(r.resolve())
