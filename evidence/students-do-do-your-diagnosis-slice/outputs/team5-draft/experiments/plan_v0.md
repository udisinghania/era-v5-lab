# Team 5 experiment plan v0

REVIEW DRAFT — 25 October 2026. No training results or architecture decisions are claimed.

## Objective
Deliver a repeatable small-model baseline, sourced configuration and a plan for testing design choices. By 27 October provide usable inputs to Teams 6/7/8; by 31 October review the integrated harness and experiment plan against the authoritative gate specification.

## Draft files and execution
- configs/config_v0.yaml: defaults and their sources. Values are provisional Team 5 choices.
- harness/run.py: tiny causal Transformer and synthetic token training.
- experiments/plan_v0.md: experiment arms, dependencies and acceptance criteria.

Requires Python, PyTorch and PyYAML. Pin actual environment versions before handoff. From this draft folder:

```text
python harness/run.py --config configs/config_v0.yaml --out runs/a
python harness/run.py --config configs/config_v0.yaml --out runs/b --compare runs/a
```

Use new output directories. The comparison requires matching manifests and exact equality of every step loss. It does not establish repeatability across different hardware/software. GPU deterministic operations may fail if unsupported; investigate rather than disabling deterministic checks silently.

Current model: standard embedding, learned positional embedding, causal attention, pre-norm Transformer blocks, GELU, 4x hidden feed-forward dimension, zero dropout, final LayerNorm, untied output head. AdamW weight decay is 0.01. These code-level choices are provisional sources too; move them into sourced configuration before the final handoff so every adjustable setting is recorded. Synthetic random data verifies execution and reproducibility, not model quality.

## Experiment arms
All thresholds and budgets here are proposals for review, not lab requirements or measured estimates.

| Arm | Change | Metric | Proposed pass bar | GPU hours |
|---|---|---|---|---|
| R0 | Repeat identical synthetic baseline twice | All per-step training losses, finite loss | Exact loss sequence equality, identical recorded setup | 0 on CPU; optional GPU pair capped at 0.25 total |
| B0 | Small baseline on agreed real training data | Held-out token cross-entropy, tokens/s, peak memory | Finite loss and complete reproducible validation; establishes reference | 0.5 pilot cap |
| K1 | Substitute Team 4 KE2 for reference embedding | Output/gradient correctness, held-out loss, speed, memory | Team 4 reference tests pass; proposed mean validation loss <= 1.01 x B0 at matched training tokens; report resource effect | 0.5 pilot cap |
| A1 | One lead-approved architecture alternative, selection pending | Held-out loss and targeted resource metric | BLOCKED until alternative and resource improvement threshold are specified; proposed loss <= 1.01 x B0 | 0.5 reserved cap |

B0/K1/A1 are not implemented. Agree data/tokenizer, held-out split, architecture alternatives and acceptance thresholds before launching them. Hold tokenizer, validation data, training-token budget, batch policy and precision consistent; report parameter counts and differences. A single-seed pilot is preliminary; agree a multi-seed budget before a final architecture decision.

Initial proposed reservation: 1.5 GPU-hours for quality pilots plus up to 0.25 for optional GPU repeatability. GPU-hours = GPU count x wall-clock hours. Record GPU model, pilot throughput and commit, then revise estimates before longer runs. Stop at the cap and report incomplete work if necessary.

## Inputs and handoffs
| Direction | Item | Date | Action |
|---|---|---|---|
| Incoming, Team 4 | KE2 output shape | 27 Oct | Confirm dimension meanings, layout, dtype, return structure, backward API and implementation availability |
| Outgoing, Team 6 | Harness + small configs | 27 Oct | Supply run command, environment, repeatability evidence and commit; agree timing hooks |
| Outgoing, Team 7 | Config v0 | 27 Oct | Supply field meanings and launch command; agree checkpoint interface |
| Outgoing, Team 8 | Harness metric names | 27 Oct | Agree names, units, averaging and logger API |
| Incoming, Team 8 | Trainer logger and alarms | 29 Oct | Integrate and verify flush/alarm behaviour; rerun loss comparison |
| Incoming, Team 9 | Benchmark fingerprints | 31 Oct | Confirm how these apply to real experiment data |
| Incoming, Team 2 | Indic rules for spec v1 | Not stated | Confirm applicable rules, owners and tests |

Metric proposal: step = completed optimizer updates; train_loss = mean token cross-entropy from that update's forward pass before the update; learning_rate = rate used for that update. Local draft logging occurs every step. Team 8's integrated writer must meet its ten-step flush requirement. Validation, timing, system metrics and MFU are pending; agree their definitions with Teams 6/8.

## Schedule
- 25 Oct: review defaults, assign owners, agree interfaces, run draft baseline.
- 26 Oct: repeat in fresh processes and save comparison evidence; independent teammate follows run instructions.
- 27 Oct: hand off baseline/config/metric contract with a commit ID; integrate KE2 if available and identify pending connections explicitly.
- 29 Oct: integrate Team 8 monitoring and repeat verification.
- 31 Oct: complete reviewed configuration/plan and integrated evidence. Verify gate ownership and outstanding dependencies.

## Before treating this as a submission
- Run the draft in the agreed pinned environment; syntax checking alone does not validate training.
- Make every training/model setting configurable with default and source, including current code-level choices above.
- Add actual data loading and fixed validation before claiming quality experiments passed.
- Integrate KE2 against its confirmed contract; output shape documentation alone is not implementation.
- Integrate Team 8 logger/alarms and agree checkpoint/timing contracts.
- Record exact commit/environment and attach run evidence.
- Obtain the authoritative spec v1 and rule harm-test requirements. Training repeatability does not replace data-cleaning harm tests. The final architecture-freeze date is not established by the supplied text.
- Lab repository placement is teams/05-architecture/<topic>/<file>; the lead chooses topic names. These local drafts have not been submitted or copied into the lab repository.
