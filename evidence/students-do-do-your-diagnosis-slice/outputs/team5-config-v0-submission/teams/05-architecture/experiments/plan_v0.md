# G5 experiment plan v0 â€” current-project proposals

Prepared 25 October 2026. TSAI approval is required; approval has not been obtained. This plan does not inherit an earlier cohort's curriculum, optimizer schedule or model dimensions. Model-size decisions remain open until TSAI supplies them on 31 October. Final config freeze is 14 November, followed by dry run 1, dry run 2 and launch config.

## Reference and controls

Use configs/tiny_v0.yaml only as a filled engineering control: 2 blocks, width 96, 3 attention heads, 2 experts, top-1 routing, per-expert width 192 and context 64. These are explicitly sourced Team 5 smoke-test choices, not TSAI production sizes. configs/config_v0.yaml is the open-size handoff template and cannot be launched until its null fields are resolved.

Use the current fixed multilingual pilot train/validation splits and pinned Brahmic tokenizer. Preserve the dataset's licence/source metadata and group separation. Kronecker input embedding is the current user requirement; the supplied reference library is not assumed to be the incoming KE2 component. G4 supplies the KE2 output shape on 27 October. Hold dataset, tokenizer, train-token budget, seed, effective batch, precision and validation windows fixed within each controlled comparison. Do not train on benchmark test splits.

## Arms

All GPU-hour numbers below are provisional budget caps, not measured runtime estimates or assigned hardware. GPU-hours = number of GPUs x elapsed wall-clock hours, including the overhead actually used. No additional arm starts until the required inputs, implementation, acceptance bar and compute allocation are reviewed.

| Arm | Question / change | Metric | Predeclared pass bar | GPU-hour cap | State |
|---|---|---|---|---:|---|
| R0 | Two independently initialized tiny runs, seed 1234 | Every-step NTP/aux/total loss trace; finite values; held-out subset loss | Empty diff of all training loss traces; all reported values finite; last-10 mean NTP below first-10 mean; final held-out subset loss below initial | 0.10 total | PASS: two independent 50-step local GPU runs, seed 1234; see evidence/seed1234_review.json |
| K0 | Integrate G4 KE2 against its reference | Output shape, forward/gradient reference errors, finite short-run loss | Shape exactly matches agreed contract; FP32 reference comparison atol=1e-6, rtol=1e-5, subject to agreement with G4/G6 BEFORE execution; same-setup seed-1234 repeat passes | 0.25 | Blocked on G4 contract/implementation; do not equate old KE reference with KE2 |
| L0 | Integrate G8 writer and alarms | Metric event counts/values, flush cadence, synthetic alarm triggers | Required metrics emitted at correct optimizer steps; writer flushes every 10 steps and on close; controlled alarm cases match G8-approved expectations; repeat losses unchanged | 0.10 | G8 input due 29 Oct |
| B0 | After TSAI sizes, establish agreed small architecture baseline | Stratified validation NTP; throughput; peak allocated memory; expert assignment counts | Valid config checker gives zero errors; finite loss/gradients; complete measurement record; reference baseline established without claiming capability from smoke data | 0.50 | Blocked on TSAI sizing, 31 Oct, and meaningful evaluation budget |
| A0 | Proposed top-1 vs top-2 routing with matched total expert architecture | Stratified validation NTP, tokens/s, peak memory, expert assignment distribution | Proposed: at equal training tokens, loss no more than 1% above B0 AND at least 5% higher throughput to adopt a faster option; quality improvements reported with their compute cost. Repeat with multiple seeds before freeze | 1.00 total pilot cap | Design proposal only; top-2 implementation not present; TSAI/lead approval required |

A0 changes active computation; report that difference rather than presenting the comparison as equal FLOPs. Adjust any experiment proposal through recorded review BEFORE results are inspected. A single-seed pilot cannot establish statistical confidence or production superiority. The fixed first-32-window validation is an engineering diagnostic, not a stratified multilingual evaluation; B0/A0 require a separately agreed held-out sampling design.

## Handoffs and dates

- 27 Oct: G7 receives config_v0.yaml with all source comments and the explicit open-size list. G6 receives harness/train.py, its dependencies, tiny_v0.yaml, run commands and verified scope. G8 receives the metric names/semantics below. The lead submits via a branch/PR; Shivanshu reviews.
- 27 Oct: G4 provides KE2 output shape; confirm tensor axes, dtype/device, return structure and reference implementation availability. Shape documentation alone is not a trained embedding implementation.
- 29 Oct: G8 provides trainer logger and alarms; integrate at the log/writer boundary in train.py and verify together.
- 31 Oct: TSAI supplies sizes. Fill the authoritative main config, update source comments, then require check_config.py to return zero errors. Demonstrate independent runs with seed 1234 and empty per-step loss diff, decreasing loss and no NaN. Obtain TSAI approval for this experiment plan.
- Weeks 2-4: design experiments; config freeze 14 Nov; frozen config in dry run 1, then dry run 2 and launch config. Week 1 does not freeze final architecture.

## Metric contract for G8

- step: completed optimizer updates, integer.
- loss_ntp: cross-entropy summed over valid training targets and divided by their global count, measured before the parameter update; natural-log units per token.
- router_aux_loss: token-weighted average of per-microbatch router balancing losses; not a single whole-global-batch balance objective.
- loss: loss_ntp + router_aux_coefficient x router_aux_loss.
- valid_tokens: nonpadding supervised next-token targets in the optimizer update, globally summed.
- tokens_per_second: aggregate valid targets / maximum rank elapsed step time. Includes loading/transfers/reductions, excludes setup/evaluation; a harness measurement, not G6's final performance standard.
- learning_rate: rate used for that optimizer update.
- router_counts: assigned valid targets by layer/expert, globally summed.
- peak_memory_allocated_bytes: rank-0 PyTorch allocator peak only; not maximum across ranks or total device memory.
- val_loss_ntp: token-weighted held-out NTP over a fixed recorded validation subset; router loss excluded.

The local writer is a temporary implementation with ten-step flush and normal-close flush. G8's actual writer/alarms and recovery behavior remain pending. Metric identities include run/config/data/tokenizer/source/environment fingerprints in each run manifest. Loss traces exclude nondeterministic timing fields.

## Current limitations

No production size is approved. No earlier-cohort default is an accepted source. The two-GPU results from earlier exploratory settings are not evidence for this newly sourced seed-1234 control. Optional DeepSpeed work stays outside this submission's required training path; no ZeRO success is claimed. Checkpoint restore and G7 launcher integration remain separate work. Raw data/token arrays, private rosters, local environments and checkpoints must not be committed with this code.
