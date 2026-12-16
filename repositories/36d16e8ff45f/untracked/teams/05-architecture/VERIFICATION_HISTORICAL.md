# Verification provenance after reversibility-contract addition

The full82-test and30-step CPU/CUDA outputs below belong to the **pre-reversibility** release. Current config/checker/model-guard edits are covered by evidence/reversibility_targeted_tests.json and verification.json. No new reversible training or full post-edit training gate is claimed. The earlier verified ZIP is preserved as team5-unified-master-before-reversibility.zip.

---

# Executed master verification — 27 Oct 2026

Snapshot upstream: 13bd540944a58b55c936d400d70120f958a38802. PyTorch2.5.1, Windows, RTX3070 Laptop GPU8GiB. Same-device comparisons only; CPU/CUDA are not expected to match one another.

## handover_default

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
WAITING distributed.zero_stage: TSAI/G7 sizing decision
WAITING distributed.stage3_param_persistence_threshold: TSAI/G7 sizing decision
WAITING distributed.reduce_bucket_size_elements: TSAI/G7 sizing decision
WAITING distributed.stage3_prefetch_bucket_size_elements: TSAI/G7 sizing decision
WAITING data_curriculum.global_tokens_per_step: TSAI/G7 sizing decision
WAITING data_curriculum.stage_1_warmup.seq_len: TSAI/G7 sizing decision
WAITING data_curriculum.stage_2_main.seq_len: TSAI/G7 sizing decision
WAITING data_curriculum.stage_3_anneal.seq_len: TSAI/G7 sizing decision
35 declared pending sizes; dimension checks deferred; NOT a runnable production configuration
0 errors
Exit code: 0
```

## tiny_executable

```text
C:\Users\udisi\Documents\Codex\2026-08-01\now\outputs\Assignment_6\.trainenv\Scripts\python.exe teams/05-architecture/harness/check_config.py teams/05-architecture/configs/config_v0.yaml --override teams/05-architecture/configs/tiny_moe.yaml --require-executable
0 errors
Exit code: 0
```

## strict_production_pending

```text
C:\Users\udisi\Documents\Codex\2026-08-01\now\outputs\Assignment_6\.trainenv\Scripts\python.exe teams/05-architecture/harness/check_config.py teams/05-architecture/configs/config_v0.yaml --strict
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
WAITING distributed.zero_stage: TSAI/G7 sizing decision
WAITING distributed.stage3_param_persistence_threshold: TSAI/G7 sizing decision
WAITING distributed.reduce_bucket_size_elements: TSAI/G7 sizing decision
WAITING distributed.stage3_prefetch_bucket_size_elements: TSAI/G7 sizing decision
WAITING data_curriculum.global_tokens_per_step: TSAI/G7 sizing decision
WAITING data_curriculum.stage_1_warmup.seq_len: TSAI/G7 sizing decision
WAITING data_curriculum.stage_2_main.seq_len: TSAI/G7 sizing decision
WAITING data_curriculum.stage_3_anneal.seq_len: TSAI/G7 sizing decision
attention.kv_heads: MISSING_VALUE
attention.kv_lora_rank: MISSING_VALUE
attention.q_lora_rank: MISSING_VALUE
attention.qk_head_dim: MISSING_VALUE
attention.qk_nope_head_dim: MISSING_VALUE
attention.qk_rope_head_dim: MISSING_VALUE
attention.query_heads: MISSING_VALUE
attention.rope_scaling.original_max_position_embeddings: MISSING_VALUE
attention.sliding_window_size: MISSING_VALUE
attention.v_head_dim: MISSING_VALUE
data_curriculum.global_tokens_per_step: MISSING_VALUE
data_curriculum.stage_1_warmup.seq_len: MISSING_VALUE
data_curriculum.stage_2_main.seq_len: MISSING_VALUE
data_curriculum.stage_3_anneal.seq_len: MISSING_VALUE
distributed.cp_size: MISSING_VALUE
distributed.dp_size: MISSING_VALUE
distributed.ep_size: MISSING_VALUE
distributed.reduce_bucket_size_elements: MISSING_VALUE
distributed.stage3_param_persistence_threshold: MISSING_VALUE
distributed.stage3_prefetch_bucket_size_elements: MISSING_VALUE
distributed.tp_size: MISSING_VALUE
distributed.zero_stage: MISSING_VALUE
embedding.ke2.output_dim: MISSING_VALUE
embedding.output_dim: MISSING_VALUE
model.d_ff: MISSING_VALUE
model.hidden_size: MISSING_VALUE
model.num_layers: MISSING_VALUE
moe.latent_size: MISSING_VALUE
moe.moe_intermediate_size: MISSING_VALUE
moe.num_experts: MISSING_VALUE
moe.num_experts_per_tok: MISSING_VALUE
moe.num_shared_experts: MISSING_VALUE
moe.shared_experts: MISSING_VALUE
moe.shared_intermediate_size: MISSING_VALUE
training.sequence_length: MISSING_VALUE
35 declared pending sizes; dimension checks deferred; NOT a runnable production configuration
35 errors
Exit code: 1
```

## Full unittest discovery

```text
python -m unittest discover -s teams/05-architecture/tests -v

----------------------------------------------------------------------
Ran 82 tests in 397.502s

OK
```

Full raw output: evidence/unit_tests.txt (no test skips).

## cpu fresh-process gates

```text
git diff --no-index -- run1.log run2.log
# stdout is completely empty; exit code 0
30 fixture CE updates strictly decrease: True
NaNs: 0
Seed repeat: EMPTY DIFF
Checkpoint15+15: EMPTY DIFF
XAI on/off: EMPTY DIFF
Final state hashes identical: True
First CE: 11.696767171223959
Last CE: 9.538369920518663
```

## cuda fresh-process gates

```text
git diff --no-index -- run1.log run2.log
# stdout is completely empty; exit code 0
30 fixture CE updates strictly decrease: True
NaNs: 0
Seed repeat: EMPTY DIFF
Checkpoint15+15: EMPTY DIFF
XAI on/off: EMPTY DIFF
Final state hashes identical: True
First CE: 11.696767171223959
Last CE: 9.538361443413628
```

Exact raw-byte equality, Python unified_diff and native git diff --no-index were verified for CE and total-loss files for every pair, producing no diff and exit0. The installed MSYS GNU diff could not start because Windows blocked its named-object access; no claim of executing that binary successfully is made. On Linux the documented diff -u commands check these same byte-identical files. Exact native diff commands/results are in evidence/diff_commands.json. Logs are copied into evidence/cpu_gates/run1.log and run2.log and evidence/operational_gates/run1.log and run2.log. Numerical/state comparisons are also asserted in verification.json. Optional selected-slot dispatch CUDA training repeats matched exactly. Decimal/hex traces are round-trip exact. The no-tokenizer/no-config/no-output CPU CLI also completed.

Source hashes recorded by all master gate runs match final harness/config files. No original teammate file changed. No G4 implementation, production size approval, trained SAE or merged Linux distributed-kernel certification is implied. Proposed experiment costs are not measured results.
