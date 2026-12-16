# Settings without an independent runtime switch

The following leaves are descriptive, fixed capabilities, aliases or pending contracts; they are not silently ignored architecture options. Every setting has source/type validation. Inactive conditional controls (MLA ranks in GQA, latent width in standard MoE, disabled SAE) are indexed separately in the full ledger.

| Key | Role | Enforcement / meaning |
|---|---|---|
| `meta.schema_version` | validated_contract_or_alias | Schema version, enforced; not an architecture switch. |
| `meta.profile` | validated_contract_or_alias | Validator profile and fixture/research gate. |
| `meta.target` | descriptive_metadata | Descriptive metadata; no domain-specific behavior (intentionally). |
| `tokenizer.identifier` | descriptive_metadata | Artifact label only; SHA256 is authoritative at runtime. |
| `tokenizer.pad_multiple` | validated_contract_or_alias | Alignment validation only; padded_vocab_size controls actual head width. |
| `embedding.type` | validated_contract_or_alias | Only kronecker accepted; enforced fixed capability. |
| `embedding.implementation` | validated_contract_or_alias | Only vendored reference_v1 accepted; not a G4 module loader. |
| `embedding.output_dim` | validated_contract_or_alias | Validator alias for post-adapter model width; runtime uses model.hidden_size. |
| `embedding.ke2.layout` | validated_contract_or_alias | Only batch_sequence_hidden supported; enforced interface. |
| `embedding.ke2.adapter` | validated_contract_or_alias | Legacy alias fixed to none; actual projection is ke2_projection_adapter. |
| `model.ffn_multiple_of` | validated_contract_or_alias | FFN alignment constraint only; concrete FFN widths instantiate layers. |
| `model.norm_type` | validated_contract_or_alias | Only RMSNorm implemented; validator-enforced capability. |
| `model.norm_placement` | validated_contract_or_alias | pre_norm/peri_norm changes block normalization. |
| `model.norm_gain` | validated_contract_or_alias | Must remain true; gain parameters retained. |
| `model.residual` | validated_contract_or_alias | Only standard executable; midpoint is pending in reversibility. |
| `reversibility.method` | validated_contract_or_alias | Pending reconstruction/backward contract; validated, no reversible computation. |
| `reversibility.contract_status` | validated_contract_or_alias | Pending reconstruction/backward contract; validated, no reversible computation. |
| `reversibility.equations_ref` | validated_contract_or_alias | Pending reconstruction/backward contract; validated, no reversible computation. |
| `reversibility.segment_layers` | validated_contract_or_alias | Pending reconstruction/backward contract; validated, no reversible computation. |
| `reversibility.preserve_rng_state` | validated_contract_or_alias | Pending reconstruction/backward contract; validated, no reversible computation. |
| `reversibility.count_router_updates_once` | validated_contract_or_alias | Pending reconstruction/backward contract; validated, no reversible computation. |
| `reversibility.reconstruction_dtype` | validated_contract_or_alias | Pending reconstruction/backward contract; validated, no reversible computation. |
| `reversibility.reconstruction_rtol` | validated_contract_or_alias | Pending reconstruction/backward contract; validated, no reversible computation. |
| `reversibility.reconstruction_atol` | validated_contract_or_alias | Pending reconstruction/backward contract; validated, no reversible computation. |
| `reversibility.gradient_rtol` | validated_contract_or_alias | Pending reconstruction/backward contract; validated, no reversible computation. |
| `reversibility.gradient_atol` | validated_contract_or_alias | Pending reconstruction/backward contract; validated, no reversible computation. |
| `attention.qk_norm` | validated_contract_or_alias | Validated alias of use_qk_norm, not a second toggle. |
| `attention.dropout` | validated_contract_or_alias | Must be zero for this reference; no dropout runtime implemented. |
| `attention.bias` | validated_contract_or_alias | Must be false; no ignored arbitrary attention biases. |
| `moe.activation` | validated_contract_or_alias | Only SwiGLU accepted; expert activation is fixed, not an arbitrary runtime selector. |
| `moe.num_shared_experts` | validated_contract_or_alias | Validated alias of shared_experts; change both in overrides. |
| `moe.dropless` | validated_contract_or_alias | Validated alias of dropless_moe; change both in overrides. |
| `optimizer.mup_attention_scaling` | validated_contract_or_alias | Only inverse_head_dim accepted; mup_enabled activates that fixed scaling rule. |
| `optimizer.embedding_weight_decay` | validated_contract_or_alias | Validated alias of ke2_wd; change both in overrides. |
| `data.bpb_denominator` | validated_contract_or_alias | Fixed exact_scored_token_bytes accounting, enforced. |
| `data.document_attention` | validated_contract_or_alias | Fixed isolated document windows, enforced. |
| `data.loss_normalization` | validated_contract_or_alias | Fixed valid_tokens summed objective, enforced. |
| `distributed.dp_size` | validated_contract_or_alias | Distributed contract/guard only; CLI runtime rejects nontrivial topology or ZeRO-3. No collectives or sharding. |
| `distributed.ep_size` | validated_contract_or_alias | Distributed contract/guard only; CLI runtime rejects nontrivial topology or ZeRO-3. No collectives or sharding. |
| `distributed.tp_size` | validated_contract_or_alias | Distributed contract/guard only; CLI runtime rejects nontrivial topology or ZeRO-3. No collectives or sharding. |
| `distributed.cp_size` | validated_contract_or_alias | Distributed contract/guard only; CLI runtime rejects nontrivial topology or ZeRO-3. No collectives or sharding. |
| `distributed.zero_stage` | validated_contract_or_alias | Distributed contract/guard only; CLI runtime rejects nontrivial topology or ZeRO-3. No collectives or sharding. |
| `distributed.moe_sharding_strategy` | validated_contract_or_alias | Distributed contract/guard only; CLI runtime rejects nontrivial topology or ZeRO-3. No collectives or sharding. |
| `distributed.zero3_shard_dense_params` | validated_contract_or_alias | Distributed contract/guard only; CLI runtime rejects nontrivial topology or ZeRO-3. No collectives or sharding. |
| `distributed.keep_router_in_fp32_under_zero` | validated_contract_or_alias | Distributed contract/guard only; CLI runtime rejects nontrivial topology or ZeRO-3. No collectives or sharding. |
| `distributed.stage3_param_persistence_threshold` | validated_contract_or_alias | Distributed contract/guard only; CLI runtime rejects nontrivial topology or ZeRO-3. No collectives or sharding. |
| `distributed.reduce_bucket_size_elements` | validated_contract_or_alias | Distributed contract/guard only; CLI runtime rejects nontrivial topology or ZeRO-3. No collectives or sharding. |
| `distributed.stage3_prefetch_bucket_size_elements` | validated_contract_or_alias | Distributed contract/guard only; CLI runtime rejects nontrivial topology or ZeRO-3. No collectives or sharding. |
| `distributed.overlap_comm` | validated_contract_or_alias | Distributed contract/guard only; CLI runtime rejects nontrivial topology or ZeRO-3. No collectives or sharding. |
| `data_curriculum.packing_mode` | validated_contract_or_alias | Only document_isolated supported; no general bin packing. |
| `data_curriculum.fim_rate` | validated_contract_or_alias | Only zero accepted; FIM markers/transforms unimplemented. |
| `data_curriculum.enforce_token_batch_invariance` | validated_contract_or_alias | Must be true; runtime trims final targets to exact VALID-token budget. |
| `data_curriculum.reset_position_ids_on_eos` | validated_contract_or_alias | Must be true; boundary_metadata always resets positions. |
| `data_curriculum.intra_document_causal_mask` | validated_contract_or_alias | Must be true; document equality mask always active. |
| `explainability.track_perplexity_and_bpb` | validated_contract_or_alias | Must be true; mandatory metric policy, not a disable switch. |
| `precision.param_dtype` | validated_contract_or_alias | Fixed float32 capability enforced by validator; no dtype conversion runtime. |
| `precision.compute_dtype` | validated_contract_or_alias | Fixed float32 capability enforced by validator; no dtype conversion runtime. |
| `precision.grad_reduce_dtype` | validated_contract_or_alias | Fixed float32 capability enforced by validator; no dtype conversion runtime. |
| `precision.router_dtype` | validated_contract_or_alias | Fixed float32 capability enforced by validator; no dtype conversion runtime. |
| `precision.loss_dtype` | validated_contract_or_alias | Fixed float32 capability enforced by validator; no dtype conversion runtime. |
| `evaluation.exclude_aux_loss_from_val` | validated_contract_or_alias | Must be true; validation always CE-only. |
| `evaluation.compute_token_ppl` | validated_contract_or_alias | Must be true; mandatory PPL output. |
| `evaluation.compute_bpb` | validated_contract_or_alias | Must be true; mandatory exact byte accounting. |

See SIGNOFF_AUDIT.md for the tunable/algorithm/protocol constants table, and evidence/signoff/numeric_literals.csv for every numeric literal in the requested four modules.
