# Sessions 8–14: learning map and 26 October sync

Prepared 25 October 2026. Read-only review: extracted all PDF text, inspected relevant sections, and rendered/read selected decision pages. No new training, remote upload, code/config change or reminder was started for this review. Page references below are PDF positions; printed footer pagination can differ.

## 1. How each session helps

| Session | Main relevance | Start here (PDF pages) | Current work connection |
|---|---|---|---|
| 8 | Attention, causality, RoPE, head layout, cache and long-context trade-offs | 1–7, 29–31, 60–62 | Explain [B,T,D], causal masks and which geometry stays open |
| 9 | Output classifier, exact next-token loss, memory cost, factored-head questions | 2–3, 12–15, 29–30, 58 | Understand loss_ntp; Kronecker input does not remove dense output head |
| 10 | Forward/backward, valid-token normalization, accumulation, clipping and monitoring | 16, 37–39 | Explain the actual train.py loop and propose missing grad-norm logging |
| 11 | AdamW, decay groups, schedules, optimizer comparison | 17–18, 34–36 | Justify optimizer fields; avoid decay of normalization scales/biases; distinguish tiny constant-LR control from long-run WSD/warmup guidance |
| 12 | Data parallelism, ZeRO stages and memory/communication trade-offs | 2, 13–17, 27–29 | Understand why DDP replicates training state and why ZeRO-3 changes parameter lifetime |
| 13 | Tensor/pipeline/context parallelism and reversibility | 19–20, 54–65 | Longer-term systems experiments, not mandatory complexity for the tiny week-1 harness |
| 14 | Experts, routing, total vs active parameters, balancing and growth | 3–9, 17, 23–24, 51–52 | Explain the MoE in plain terms and turn future routing choices into experiments |

Inputs are the PDFs in the user's Downloads folder. These are teaching materials containing principles, worked reference models, historical cohort examples and V5 planning statements. They are not all interchangeable kinds of authority.

## 2. Authority and source policy

The latest direct instructor clarification controls week-1 deliverables and timing. Keep production sizes open until TSAI supplies them on 31 October, even where an older session uses a numerical worked example or earlier planning assumption. Session 8 pages 60–62 itself warns against inheriting the earlier cohort's attention configuration; session 14 uses a published Qwen reference shape to make arithmetic concrete. Do not turn either into an unreviewed V5 size assignment.

Use current session principles as documented sources where applicable. Historical V4 values/examples can be studied as context or failure analysis; the instructor's latest instruction excludes using the old cohort as the V5 recipe. New Team 5 hypotheses must be labeled provisional and tested; PyTorch defaults are implementation defaults, not automatically optimal model settings.

## 3. Is a 100M DDP experiment required now?

No explicit 100M-parameter or DDP/DeepSpeed requirement appears in the latest week-1 instruction. It requires a tiny MoE, sourced config, missing-value/source checker, seed-1234 same-step loss repeatability, metric handoffs and experiment plan. Two 20-step 100M DDP runs already exist for the older exploratory prototype and have matching traces. They demonstrate that prototype's engineering behavior, not adoption of its dimensions, optimizer recipe or final V5 architecture.

Delay further 100M work until it answers a stated question with a metric, acceptance bar and GPU-hour budget, particularly once TSAI provides sizes. DDP is an execution method; passing a distributed repeatability test does not establish architecture quality. Keep effective batch, sample order, precision and valid-target denominators controlled for comparisons.

## 4. Does the original Kronecker + small-model + config idea make sense?

Yes, as a reference harness. Write a config, use it to construct a tiny model, load fixed data/tokenizer, run the training step, and save evidence. It is not necessary to pretrain a capable model or copy a large open-weight model's config to accomplish week 1.

The delivered source of truth is config_v0.yaml, because the instructor requires inline source comments. Standard JSON has no comments. An optional config.json may be generated as a machine-readable snapshot of resolved settings, but must not become an independently edited second master. config_v0 keeps production sizes open; tiny_v0 contains documented control sizes for execution.

Kronecker input projection and the output classifier are separate design questions. Session 9 explicitly identifies factored output-head evaluation as an open proxy-scale experiment. The current tiny control's 13,665,120 total parameters include 12,582,912 in the dense output classifier. It is predominantly a mechanics/reproducibility test, not evidence for final long-context or expert-capacity choices.

## 5. Gaps the materials expose

- Session 10 calls for grad-norm logging. The current candidate clips gradients and fails on nonfinite norm, but does not yet emit the norm as a metric. Review adding it with G8.
- Session 11 excludes normalization scales and biases from decay. The current candidate puts all trainable parameters into one AdamW group, so it does not implement that grouping yet.
- Session 11 describes warmup, WSD and update-to-weight monitoring. The tiny 50-step control explicitly uses constant LR and lacks per-layer update/weight metrics. Do not present it as the final production optimizer recipe.
- Session 14 discusses richer routing/balancing and grouped computation. The reference is a simple top-1 control, not a full implementation of every mechanism in the lecture.
- Fixed first-window validation is a small engineering subset, not broad multilingual quality evidence.

These are review findings, not code changes made silently in this turn. Once the team adopts a change, update config comments/metric contracts/tests and repeat affected reproducibility checks on that source version.

## 6. 27 October versus 31 October

By 27 Oct: config_v0 with sources and open sizing for G7; check_config; tiny harness and filled small configs for G6; metric names/semantics for G8; experiment plan with bars/budgets. Create the reviewed PR through the instructed flow; Shivanshu reviews.

By 31 Oct: fill TSAI sizes and rerun the checker to zero errors; demonstrate independent seed-1234 empty-diff runs with declining loss/no NaN; obtain TSAI approval for the plan. G4 shape is due 27 Oct and G8 logger/alarms 29 Oct. Final freeze is 14 Nov, not 31 Oct.

## 7. Tomorrow's sync: Monday 26 October, 8 PM IST

Suggested 40-minute agenda:

- 8:00–8:05: confirm instructor scope, delivery dates and owner of each file/handoff.
- 8:05–8:15: read config_v0 and tiny_v0 side by side; explain default, source and intentionally open sizes.
- 8:15–8:25: trace one batch: token IDs -> Kronecker vectors -> causal attention -> router/experts -> output logits -> valid-token cross-entropy -> backward -> clipping -> optimizer update.
- 8:25–8:35: inspect checker failure examples and seed-1234 traces; decide optimizer grouping and G8 monitoring gaps explicitly.
- 8:35–8:40: agree experiment questions/budgets, handoff interfaces and branch/PR reviewer path.

Questions to settle: what schema does G7 expect; which KE2 contract fields are known; who adds grad_norm; which session-guided optimizer settings belong in the control versus production draft; what scientific question would justify the next 100M run; who owns the PR and TSAI plan approval.

Before the sync, prioritize sessions 10 and 14 for training-loop/MoE understanding, then session 9 for loss and session 11 for optimizer choices. Study the selected session 8 pages for attention fundamentals. Sessions 12/13 deepen systems understanding without requiring those systems to be implemented before the week-1 handoff.
