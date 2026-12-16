# Current pre-handover verification — 27 Oct

Current source revision: final sign-off audit, 235 leaves, 28 parents, 34 pending sizes. Historical verification is in VERIFICATION_HISTORICAL.md; it is not the current source proof.

## base_no_flags

```text
C:\Users\udisi\Documents\Codex\2026-08-01\now\outputs\Assignment_6\.trainenv\Scripts\python.exe teams/05-architecture/harness/check_config.py teams/05-architecture/configs/config_v0.yaml
WAITING embedding.output_dim: TSAI/G7 sizing decision
WAITING embedding.ke2.output_dim: G4 output-shape contract
WAITING model.d_ff: TSAI/G7 sizing decision
WAITING model.hidden_size: TSAI/G7 sizing decision
WAITING model.num_layers: TSAI/G7 sizing decision
WAITING attention.v_head_dim: TSAI/G7 sizing decision
WAITING attention.kv_lora_rank: TSAI/G7 sizing decision
WAITING attention.q_lora_rank: TSAI/G7 sizing decision
WAITING attention.qk_nope_head_dim: TSAI/G7 sizing decision
WAITING attention.qk_rope_head_dim: TSAI/G7 sizing decision
WAITING attention.sliding_window_size: TSAI/G7 sizing decision
WAITING attention.rope_scaling.original_max_position_embeddings: TSAI/G7 sizing decision
WAITING attention.query_heads: TSAI/G7 sizing decision
WAITING attention.kv_heads: TSAI/G7 sizing decision
WAITING attention.qk_head_dim: TSAI/G7 sizing decision
WAITING moe.num_shared_experts: TSAI/G7 sizing decision
WAITING moe.num_experts: TSAI/G7 sizing decision
WAITING moe.num_experts_per_tok: TSAI/G7 sizing decision
WAITING moe.shared_experts: TSAI/G7 sizing decision
WAITING moe.moe_intermediate_size: TSAI/G7 sizing decision
WAITING moe.shared_intermediate_size: TSAI/G7 sizing decision
WAITING moe.latent_size: TSAI/G7 sizing decision
WAITING training.sequence_length: TSAI/G7 sizing decision
WAITING distributed.dp_size: TSAI/G7 sizing decision
WAITING distributed.ep_size: TSAI/G7 sizing decision
WAITING distributed.tp_size: TSAI/G7 sizing decision
WAITING distributed.cp_size: TSAI/G7 sizing decision
WAITING distributed.stage3_param_persistence_threshold: TSAI/G7 sizing decision
WAITING distributed.reduce_bucket_size_elements: TSAI/G7 sizing decision
WAITING distributed.stage3_prefetch_bucket_size_elements: TSAI/G7 sizing decision
WAITING data_curriculum.global_tokens_per_step: TSAI/G7 sizing decision
WAITING data_curriculum.stage_1_warmup.seq_len: TSAI/G7 sizing decision
WAITING data_curriculum.stage_2_main.seq_len: TSAI/G7 sizing decision
WAITING data_curriculum.stage_3_anneal.seq_len: TSAI/G7 sizing decision
34 declared pending sizes; dimension checks deferred; NOT a runnable production configuration
0 errors
exit code: 0
```

## tiny_override

```text
C:\Users\udisi\Documents\Codex\2026-08-01\now\outputs\Assignment_6\.trainenv\Scripts\python.exe teams/05-architecture/harness/check_config.py teams/05-architecture/configs/config_v0.yaml --override teams/05-architecture/configs/tiny_moe.yaml
0 errors
exit code: 0
```

## tiny_executable

```text
C:\Users\udisi\Documents\Codex\2026-08-01\now\outputs\Assignment_6\.trainenv\Scripts\python.exe teams/05-architecture/harness/check_config.py --override teams/05-architecture/configs/tiny_moe.yaml --require-executable
0 errors
exit code: 0
```

## Full tests

```text
python -m unittest discover -s teams/05-architecture/tests -v
Ran 104 tests in 136.055s

OK
exit code: 0
```

## Same-environment repeat / resume / XAI isolation

Loss files, not console timing summaries, were compared. Native git diff --no-index exited0 with empty stdout/stderr; Python unified_diff was also empty and raw bytes equal. This Windows verification did not use GNU diff.exe.

cpu: 30 steps; CE 11.696767171223959 -> 9.5383699205186634; strictly decreasing CE and total=True; NaNs0. Repeat, 15+15 resume and XAI off traces and final model hashes match exactly. All recorded harness/config hashes match delivered sources.

cuda: 30 steps; CE 11.696767171223959 -> 9.5383614434136277; strictly decreasing CE and total=True; NaNs0. Repeat, 15+15 resume and XAI off traces and final model hashes match exactly. All recorded harness/config hashes match delivered sources.

Full unedited outputs: evidence/signoff/unit_tests.txt, commands.json, verification.json. CPU traces: evidence/signoff/cpu_final/. CUDA traces: evidence/operational_gates/. This is a tiny FP32 fixture gate, not a production-quality result.

Comment-only cleanup: teammate names in config_v0.yaml source comments were replaced with G5 technical provenance after sign-off. Keys and values are unchanged. The training manifests retain the pre-cleanup config-file SHA256; the full training suite was not rerun for this comment-only edit.
