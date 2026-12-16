# Team 5 — inputs, assumptions and cross-team proposals

Review draft — 25 October 2026. Owners and interface proposals below need team agreement. Nothing has been sent to another team.

## 1. What we need

### From the lab / Team 5 lead

| Needed | Why | Needed by |
|---|---|---|
| Authoritative architecture brief and spec v1 / Gate 1 acceptance criteria | Establish architecture scope, applicable rules/harm tests and what must actually freeze | Before finalizing scope |
| Approved baseline and main design alternatives | Prevent arbitrary architecture experiments | Before real-data experiments |
| Sample data, tokenizer and vocabulary contract | Build meaningful model inputs and comparable losses | Before real-data experiments |
| Fixed train/validation splits and contamination policy | Prevent misleading evaluation | Before quality comparisons |
| Available hardware and compute allocation | Choose model size and realistic experiment budgets | Before GPU pilots |
| Repository topic names, owners and handoff time on 27 Oct | Put work in agreed locations and coordinate same-day dependencies | Before 27 Oct handoffs |
| Definition of reproducibility: exact or tolerance; fixed environment | Agree what counts as passing | Before acceptance |

### From other teams

| Team | Explicitly stated incoming dependency | Additional interface details to request | Date |
|---|---|---|---|
| 4 — KE2 | KE2 output shape | Axis meanings/layout; dtype/device; configurable dimensions; forward signature and return type; gradient requirements; sample input/output; reference implementation availability | 27 Oct |
| 8 — Monitoring | Trainer logger and alarms | Metric payload/API; writer lifecycle; flush policy; alarm event format and response owner; shutdown/error behaviour | 29 Oct |
| 9 — Evaluation | Benchmark fingerprints | Format, version, reference scope, matching procedure and who runs the checks | 31 Oct |
| 2 — Data B | Indic rules for spec v1 | Versioned rules, protected cases, applicable harm tests and integration owner | Date not stated |

Team 4's shape documentation is not a promise that the full KE2 implementation arrives on 27 Oct. Establish this explicitly. Also agree interfaces with Teams 6 and 7; they are consumers of Team 5 outputs, not confirmed providers of additional dated deliverables to us.

## 2. What we can assume provisionally

These choices let us build now. Record each in configuration/provenance and replace it when an authoritative input arrives.

| Provisional assumption | What it enables | Limit / revisit trigger |
|---|---|---|
| Standard embedding as initial reference | Runnable baseline before KE2 arrives | Label it standard; never claim KE2 correctness or performance |
| Tiny dense causal Transformer | Low-cost training and repeatability check | Lead approves architecture before comparative experiments |
| CPU first; optional available GPU next | Start without shared cluster availability | CPU evidence does not establish GPU reproducibility or target-GPU speed |
| Synthetic token IDs | Exercise forward/backward/update and logging | Not evidence of learning quality; replace with agreed real data |
| Fixed seed and deterministic execution | Repeated-run comparison | Same config, inputs and environment; no cross-hardware equality claim |
| Illustrative dimensions, steps and optimizer defaults | Build configurable plumbing | Not optimal choices, not KE2 requirements; justify/review before freeze |
| Simple local JSONL metrics until Team 8 integration | Debug training and share a sample payload | Does not satisfy integrated monitoring acceptance |
| Proposed pilot budgets and thresholds | Make the experiment plan reviewable | Lead approval and measured pilot throughput required before launch |

Do not assume a tokenizer, KE2 tensor contract, final architecture, production batch size, GPU allocation, Team 2/9 implementation ownership or final architecture-freeze date. The supplied text does not establish them.

## 3. What Team 5 can formulate now

| Proposal / artifact | Content | Consumers |
|---|---|---|
| Config contract | Key names, default/source format, required fields, validation and path handling | Teams 6/7, plus Team 4 where dimensions overlap |
| Harness entry point | One documented command, config argument, output directory and failure behaviour | Teams 6/7/8 |
| Embedding interface proposal | Token IDs in; per-token representations out; shape/dtype/device validation | Team 4 |
| Training-step boundaries | Identifiable embedding, attention, feed-forward, loss, backward and optimizer stages | Team 6 |
| Metric contract | Names, units, averaging, step semantics and optional evaluation events | Team 8; Team 6 for resource metrics |
| Reproducibility protocol | Two fresh processes, identical recorded setup, full loss sequence comparison | Teams 6/7/8 |
| Evidence manifest | Config/data/code identifiers, software/hardware, seed, run ID and commit/dirty status | All consuming teams |
| Checkpoint interface proposal | Model, optimizer, scheduler if used, RNG/data-order state, step and config identity | Team 7 |
| Experiment table | Baseline/change, metric, predeclared pass bar, GPU-hour budget and owner | Team 5 lead; Teams 6/9 as relevant |

These are proposals, not descriptions of completed draft features. The current runner does not implement all timing hooks, checkpoints, real-data validation or integrated monitoring.

## 4. Concrete interfaces to discuss

### With Team 4 — embedding

Proposed logical contract:
- Input: integer token IDs with shape [batch, sequence].
- Output: floating-point token representations with shape [batch, sequence, embedding_dim].
- Agree whether KE2 uses this exact layout, returns auxiliary information and supports the desired dtype/device/backward path.
- Prefer an explicit compatibility check. If embedding_dim differs from model hidden_dim, agree whether to change the model or add a learned projection. A projection is an architecture change that must be recorded.

### With Team 6 — performance

Provide the standard-embedding harness and small config by 27 Oct, independent of KE2 completion. Agree how their benchmarks call model forward, loss, backward and optimizer update. Share a representative input shape and manifest. Team 6 defines/implements its timer and correctness framework; coordinate hooks rather than claiming the draft already meets their framework.

### With Team 7 — launch and checkpoint

Provide the sourced config and run command by 27 Oct. Agree working directory/path resolution, device selection, run IDs and outputs. Propose explicit save/load entry points and checkpoint contents; Team 7 owns its ckpt.py and CPU bit-equal restore gate. Team 5 supplies model/training state compatibility, then validates the integration jointly. Current draft has no checkpoint implementation.

### With Team 8 — metrics

| Proposed field | Meaning | Type / unit |
|---|---|---|
| step | Number of completed optimizer updates | Integer |
| train_loss | Mean token cross-entropy from the forward pass for that update, before parameter update | Float, natural-log units per token |
| learning_rate | Learning rate used for that update | Float |
| val_loss | Aggregate cross-entropy over the fixed validation split, weighted by valid token count | Float; future feature |

Agree additional identity fields such as run_id and config/commit identifiers. Coordinate throughput, memory and MFU definitions with Teams 6/8. Confirm writer construction, metric call, flush/close behaviour and alarm actions. The initial draft emits each step; Team 8's integrated writer must flush every 10 steps and should define final partial-buffer handling.

## 5. Draft handoff notes to share after team review

### Team 4

Team 5 is preparing a configurable small-model harness for the 27 Oct handoff. Please confirm the KE2 forward interface, input/output shapes with axis meanings, dtype/device support, configurable output dimension, return structure and gradient requirements. Can we agree the interface before 27 Oct, and will an implementation or just the shape specification be available then? Our initial working reference uses standard embeddings; KE2 integration will be identified separately.

### Team 6

By 27 Oct Team 5 plans to provide the small-model harness, config v0, run instructions and repeatability evidence at a specific commit. Please confirm how bench.py and the correctness framework should invoke training components and which timing hooks you need. The initial baseline uses standard embeddings; KE2 status will be explicit. We will share input shapes, environment details and any known limitations with the handoff.

### Team 7

By 27 Oct Team 5 plans to share config v0 and the harness launch command. Please confirm the config fields and launch/checkpoint interface you need. We propose checkpointing model/optimizer state, any scheduler state, RNG and data-order state, completed step and config identity. Checkpoint integration is pending; we should jointly verify compatibility with your CPU restore test.

### Team 8

For the 27 Oct metric handoff, Team 5 proposes step, train_loss and learning_rate, with val_loss added after real-data validation exists. We will share precise definitions and sample records. Please confirm your logger API, required run identity fields, ten-step flushing and shutdown behaviour, plus alarm events/actions. We plan to integrate your logger and alarms after delivery on 29 Oct and verify them jointly before 31 Oct.

## 6. Final handoff checklist

- [ ] Lead confirms baseline, experiment scope and topic paths.
- [ ] Each outgoing dependency has an owner and an agreed handoff time on 27 Oct.
- [ ] Config is sourced, validated and actually consumed by the harness.
- [ ] A teammate can run the documented command.
- [ ] Repeatability evidence exists; no unrun checks labelled passed.
- [ ] Team 4 shape/API status and any implementation delay are explicit.
- [ ] Teams 6/7/8 receive a specific commit and acknowledge usability.
- [ ] Pending interfaces and gaps remain visible through the 31 Oct review.
