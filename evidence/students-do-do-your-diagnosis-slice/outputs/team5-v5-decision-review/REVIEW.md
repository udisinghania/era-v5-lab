# V5 decisions: session evidence and reference config review

Reviewed 25 October 2026. No training, runtime changes, or edits to the original submission/v1/v2 experiments. All seven linked checkpoint config files were downloaded completely, JSON-parsed, SHA256 fingerprinted and pinned to their returned Hub revisions. See reference_manifest.json and reference_configs/. The relevant PDF pages were text-read AND rendered for visual verification. The decision-section extracts and midpoint supplement are included for traceability; PDF page numbers below are one-based viewer pages, not necessarily the footer number printed on each page.

## Main finding

The course materials already supply a substantial decision agenda. We should use it to organize the config into explicit choices, evidence, implementation status, and experiments. A new config field is not an implemented model feature. The new config.json is a NON-EXECUTABLE design proposal with open production values; the existing v2 executable presets remain intact.

Two earlier framings need correction. First, Session9 treats MTP as an intended architectural direction, rather than a generic optional optimization; its head count/cost still need decisions. Second, Session13 contains the midpoint equation and primary-paper pointer. We should have located those before treating the equations as unavailable. An exact implementation contract, initial conditions and stability settings still need resolution.

## 1. Session8 - What V5 has to decide

PDF pages60-63, especially61-62.

Course direction: no stored learned absolute-position table. GQA alone only changes a constant factor in context-dependent KV storage; the intended long-context design needs an additional mechanism. The course points to linear state, sparsity or compression, while preserving sufficiently accurate retrieval somewhere in the stack.

Open: native long-context training versus later extension; mixer schedule and ratio; linear state versus compression; sparsity budget on the actual kernels; value of cross-chunk memory at target context; model width and derived head geometry.

Config implications: explicit layer schedule; train-context and target-context separately; positional method/extension settings; attention family; sparse/compressed/linear parameters; query/KV/value dimensions; cache dtype and cross-chunk state. Compare at genuinely long context and matched budgets. The tiny context64 GQA runs do not settle these questions. Do not inherit a prior cohort's ratio, width or sparsity cap.

## 2. Session9 - What V5 has to decide

PDF page58 (footer59/63).

Course direction: exact full-vocabulary softmax remains the objective. Use chunked/fused exact cross-entropy instead of materializing the full long-context logit tensor. The section positions MTP as an architectural direction, while leaving the head count and cost unresolved.

Open: dense versus factored output head, MTP head count, loss chunk size, logit-stability mechanism (z-loss/soft-cap/centering), and later alignment path.

Config implications: separate output-head parameterization from loss implementation; add factor rank/codec only conditionally; record exact CE, chunking backend/size, MTP intent/head architecture/count/loss coefficient/sharing and acceptance criteria. Keep stability alternatives distinct because they change calculations. DPO/GRPO belongs to a later phase, not a tiny base-pretraining loop.

Kronecker inputs do not remove the dense output classifier. A factorized classifier can still produce all vocabulary logits for an exact softmax; factorization and vocabulary sampling are different choices. The course's 536.9M head count comes from its worked shape, not our production commitment.

## 3. Session10 - What V5 has to decide

PDF pages37-38.

Course direction: accumulate gradients, normalize by contributing tokens, enable clipping and gradient-norm logging from step1. The 16-bytes-per-weight planning example assumes a particular state/precision layout; it is not a universal constant under mixed optimizers/sharding.

Open: training precision; clip threshold from the early gradient-norm distribution; a pre-agreed MFU intervention bar; checkpoint all or selected activations based on measured memory/throughput.

Config implications: separate parameter/compute/gradient/optimizer-state/cache precisions, clipping policy, MFU bar, accumulation/global batch semantics and checkpoint layer policy. Our FP32 check is a reference, not a completed BF16/FP8/NVFP4 decision. Our runs clipped all50 updates at0.5; the course explicitly motivates measuring before fixing that value.

## 4. Session11 - V5 Decisions

PDF page36.

Course direction: decoupled decay, norm/bias exclusions, warmup, WSD, and update-to-weight plus gradient-norm logging. Treat learning rate times decay as coupled. The section leaves optimizer choice for hidden matrices open; newer instructor guidance gives G6 a concrete Muon/AdamW benchmark split.

Open: tuned AdamW/Muon comparison, muP width sweep, separate output-head rate, and whether to decay Kronecker parameters.

Config implications: role-specific optimizer groups with independent rates/decay for body, input projection, head and possibly router; optimizer assignment and decay are separate decisions. V2 separates Muon and AdamW, but all AdamW roles still share a peak rate. That does NOT test the course's separate-head-rate or Kronecker-decay questions. Per-parameter ratios also need deliberate layer/role aggregation for G8.

The course's thousands-of-steps warmup does not fit a50-step proof run; the tiny5-step demonstration is our hypothesis, not a substituted production recipe. Tune both optimizer candidates before claiming superiority.

## 5. Session12 - V5 Decisions

PDF pages28-29.

For the session's large worked model, candidate starting layouts are ZeRO2 on32 GPUs or ZeRO3 on8; communication fraction, bucketing and overlap are part of the decision. Open: stage choice, topology, precision/hardware coupling and CPU offload.

Config implications: sharding stage, data-parallel degree, GPUs/node and nodes, buckets/overlap, offload and a memory-state model. These examples do not require our tiny pilot to use32 GPUs. DDP remains appropriate when its replicated state fits. Exported low-bit checkpoint metadata is not evidence for a from-scratch training recipe or hardware compatibility.

## 6. Session13 - V5 Decisions and midpoint supplement

V5 Decisions: PDF58. Reversibility supplement: PDF59-65.

The decision paragraph literally states96 layers, TP kept inside a node and sequence parallelism with TP. It leaves TP/DP/PP combination, context parallelism, pipeline schedule and TP4 versus8 open. The96-layer statement conflicts with the newer explicit task to leave production sizes open until31Oct. Record that conflict; follow the newer task instead of pretending either statement is absent.

The midpoint rule IS present on PDF59:

    p[l+1] = p[l-1] + 2*h*f_l(p[l])
    p[l-1] = p[l+1] - 2*h*f_l(p[l])

Here f is the specified block map. The forward uses the middle state and adds to the earlier state. This differs from our additive split-stream attention/MoE coupling. The primary paper is [Reversing Large Language Models for Efficient Training and Fine-Tuning](https://arxiv.org/abs/2512.02056).

Config implications: method identity, h, any blend/stabilization coefficient, first-step/startup rule, boundary states, final readout, reconstruction error criterion, deterministic replay policy, and parameter availability during recomputation. The later course case reports h0.25/blend0.5; those are historical case values, not approved defaults. Do not reimport a prior cohort recipe.

The paper/course warns about stability. Reversible execution does not remove weights/optimizer state, and recomputation needs weights gathered again under sharding. A successful additive-coupling proof is not midpoint verification. Source located does not mean implementation finished.

## 7. Session14 - V5 Decisions

PDF pages51-52.

Conditional on choosing MoE, course direction includes a bias used for selection only, approximate bias update0.001, separate sequence-level loss near0.0001, whole-batch load accounting, dropless grouped expert computation, FP32 router, and router freezing only during later RL.

Open: dense/MoE, total/active size, scratch/upcycling, expert count/width/shared choice and H100/B200 layout. The node-local EP8/ZeRO1 example belongs to its MoE shape and topology; it does not universally override Session12's dense-model sharding arithmetic.

Config implications: distinguish score transform, selection score/bias, selected-weight normalization, weight scaling, per-sequence versus whole-batch balancing, global count reduction, expert grouping, dropping/capacity, dispatch backend and phase-specific router freezing. V2's reference balance term is NOT the complete selection-bias plus sequence-loss controller. Merely changing its coefficient from0.01 to0.0001 would not implement the intended algorithm.

Total/active parameter accounting must include shared experts, attention, projection and head choices. Multiplying total parameters by top_k/num_experts is not a general active-parameter formula. Scratch/upcycling is a separate training initialization choice.

## Seven checkpoint configs: field lessons

These are checkpoint declarations, not the authoritative V5 spec. Full files and pinned links are in reference_manifest.json; selected values are in reference_comparison.json. Architecture-specific flags require their model code to establish exact semantics.

| Reference | Verified fields worth learning from | What to expose or avoid |
| --- | --- | --- |
| OLMoE |64 experts/top8; norm_topk_prob=false;16 query and16 KV heads; router_aux_loss_coef0.01 | Explicit selected-weight normalization and balance-loss semantics. This reference uses equal query/KV head counts; do not call every MoE a GQA model. |
| LFM2.5 |30 conv +10 full-attention entries;2 dense layers;64 experts/top4; norm_topk_prob=true; use_expert_bias=true; tied embeddings | Explicit per-layer mixer/MLP schedules and dense prefixes. Its tied token table does not transfer to our Kronecker input. |
| MiMo |Per-layer hybrid and MoE schedules; separate global/SWA Q/K/V dimensions; partial RoPE; sigmoid scores; top-k normalization; MTP field3 | Separate attention head dimensions and local/global settings; do not universally derive head width as hidden/heads. BF16 router field is checkpoint evidence, not an override of course FP32 direction. |
| DeepSeek |Nested text_config; compressed attention schedules/indexer fields; sqrtsoftplus score; selected-weight normalization; routed scale1.5; MTP field3 | Nested language versus vision config, independent score/scale/selection settings. Engram learned tables conflict with our Kronecker-only input scope unless separately authorized. |
| GLM |Nested text_config;34 linear +11 sparse-attention entries;3 dense-prefix layers; FP32 router; mHC; MTP field1 | Separate attention and MLP schedules. head_dim=0 needs implementation interpretation, not copying as a physical zero-channel head. mHC is not midpoint reversibility. |
| Kimi |routed_expert_hidden_size3584; moe_intermediate_size3072; latent_moe_use_norm=true;16 selected experts; generation top_k50; MTP field0 | Latent width, expert FFN width and latent normalization are separate. generation top_k is NOT expert count. Pin the normalization's placement from code before implementing. This checkpoint does not establish universal MTP usage. |
| Nemotron Ultra |hidden8192, moe_latent_size2048, routed FFN5120, shared FFN10240;512 routed/top22;108 component entries (48 Mamba,48 MoE,12 attention); MTP field1 | Separate latent, routed and shared widths. Component-list length is not automatically comparable with a Transformer block count. Do not copy its ReLU2 activation into SwiGLU. |

A notable trap: Nemotron's vocabulary has131072 entries, just like our Brahmic artifact, but its EOS is2 while ours is36. Equal vocabulary size does NOT mean equal tokenizer or equal KE table.

More traps:

- Kimi's generation max_length20 is not its maximum model context. Keep architecture, training, checkpoint/storage, and generation settings in separate namespaces.
- dtype and quantization_config can coexist. They describe different aspects of a published artifact, not a single universal precision switch.
- num_nextn_predict_layers counts model-specific predictor structures; do not infer total speculative-decoder depth or training loss weights from it alone.
- A field may be omitted, null, a sentinel or a default supplied by code. Missing in one config does not prove the feature is absent.
- Model configs do not generally contain the optimizer/data/training recipe. Do not infer AdamW/Muon hyperparameters from architecture JSON.

## Proposed config structure

The new config.json is a decision proposal. Each leaf has default, source IDs/reason, decision_status, and implementation. Production sizes are null. It includes tokenizer, embedding, model schedules, attention, positions, normalization, MoE/router, head/loss/MTP, optimizer roles, schedule, training, precision, reversibility, activation memory, distributed layout, logging, hardware and a separate G6 benchmark profile.

Confirmed constraints remain Brahmic and Kronecker-only inputs. Course directions are labeled as such. Candidate numerical values are hypotheses. Open choices remain null. Supported-v2 versus partial versus unimplemented is explicit. This proposal must not be passed to the v2 trainer, and the original YAML/checker remains the required submission format.

Check the proposal with check_config_design.py. It must report missing/open values honestly rather than silently considering the design runnable. The audit is provenance/structure only; it does not implement architecture modules or establish that a citation proves a choice.

## Next useful architecture experiments

1. Course-aligned balancing controller versus the existing reference, with correct global counts and sequence loss, verified independently before training.
2. Output-head alternatives at matched quality/budget, exact vocabulary loss, with explicit head parameter/memory accounting.
3. Head/input/body learning-rate and Kronecker-decay controls, with role/layer update ratios.
4. Midpoint reconstruction once startup/stability/readout contracts are agreed; compare inverse and gradients against stored FP64 reference.
5. Long-context mixer schedule and cache/compute tradeoffs at relevant lengths, not context64.

These are experiment-plan candidates. No training was launched in this review. Production numbers await TSAI, and source conflicts remain visible for the team sync.
