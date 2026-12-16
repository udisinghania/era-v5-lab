# Week-2 attention candidates — proposal for owner/lead review

Status: DRAFT, not approved and not a result. Assigned attention owner remains Revant Gupta unless the lead reassigns it. Prepared for review on 3 Nov 2026. This note completes the candidate-definition draft; it does not implement local attention.

Source: instructor Week-2 task and current experiments/plan_v1.md. Window sizes and patterns below are G5 hypotheses, not TSAI decisions or inherited V4 settings.

## Candidate definitions

Three arms total, including the baseline; below the four-arm limit. Layer numbers are 1-based. G = full-context causal GQA; L = causal sliding-window GQA. All retain RoPE, the existing Q/KV head geometry and the same position IDs. Theta stays unset until the shared baseline agreement is supplied.

| Arm | T2 layer pattern | Window size | Position method | Reason |
|---|---|---|---|---|
| attn-0 | G G G G G G G G | Full causal context, 2048 positions | RoPE; shared agreed theta, currently unset | Baseline with full access to preceding tokens |
| attn-1 | L L L G L L L G | 512 positions including the current query; global layers use full context | Same RoPE and theta as attn-0 | Test whether periodic global mixing preserves quality with a shorter local receptive field |
| attn-2 | L L L G L L L G | 1024 positions including the current query; global layers use full context | Same RoPE and theta as attn-0 | Test whether a wider local window recovers quality lost at 512 |

For local attention allow key j for query i exactly when 0 <= j <= i and i-j < window_size, intersected with the existing padding/document policy. Global layers retain the same policy without the distance limit. No sinks, KV sharing, RoPE scaling, position resets or changed head counts are introduced.

attn-1 and attn-2 each change only the attention visibility pattern relative to attn-0. Their pairwise comparison isolates window size. T1 correctness uses the same every-fourth-layer rule (global layer 4); T3 confirmation would have global layers 4 and 8. Neither T1 nor T3 is an additional candidate arm.

## Fixed controls and scoring

Use the exact T2 shape from configs/arms/t2.yaml: width 512, 8 layers, 8 query heads, 2 KV heads, 16 routed experts, one shared expert, top-2, expert branch width 768, context 2048, vocabulary 131072. Retain SwiGLU, KE1 input and dense untied output. Reversibility and MTP remain off. Use the same AdamW baseline rate for every arm; record whether it is the EXP-1 winner or the plan's provisional 0.001 fallback. Do not use a separate optimizer winner to change this family midway.

Batch 8, 1221 updates, 16384 input positions/update, 20,004,864 input positions/seed. Seeds 1234, 1235, 1236. Max 90 minutes per seed, including evaluation and writing results; 4.5 GPU-hours maximum per arm, 13.5 across these three arms. These are plan caps, not measured runtime estimates. Share one immutable training input, ordering, tokenizer-v0 artifact, G4 byte table, approved resolution and held-out evidence across the family. Training mixture remains unset until the lead confirms it.

Primary metric: val/three_group_bpb. Report val/groups/english_bpb, val/groups/code_bpb, val/groups/indic_mean_bpb and val/slices/<slice>/bpb for all 15 slices. The 11 Indic slice scores are averaged without byte weighting for the Indic group; the three groups are averaged equally. Whole-file val/bpb is supplementary. All scores exclude MTP and optimizer/router auxiliary terms.

Pass bar: three completed seeds, no NaN/Inf, all 1221 steps within 90 minutes/seed; mean three-group BPB improvement over attn-0 greater than the larger of the two arms' seed ranges. Apply the plan's code/Indic regression guard against the runner-up. The existing scorer uses the larger corresponding seed range of the two arms for that guard; the lead must confirm this interpretation. If not met, retain the baseline. Log actual perf/step_ms and tokens_per_second; G6 supplies matched step timings. No speed improvement is assumed from a dense attention mask.

## Implementation and handover status

- Existing native harness supports eager global GQA/RoPE. Local/hybrid masking is NOT implemented by this packet.
- docs/attention_proposals/*.yaml are design specifications, NOT configs accepted by train_week2.py or G6 load_config. Do not put them into configs/arms or submit them as runnable inputs.
- After owner/lead approval, add a narrowly scoped attention visibility contract to week2/config.py, week2/model.py and its tests; preserve identical initialization and parameter names across arms. Emit effective pattern/window in the manifest. Reject unsupported patterns rather than ignoring them.
- Create the approved runtime overrides under configs/arms/attention/ only after the loader accepts and enforces them. Do not modify t1/t2/t3 or the lead plan in this packet.
- Required tests: causality; inaccessible local keys; window >= length equals global for identical weights; padding and document boundaries; finite forward/backward; repeated seed runs; checkpoint resume. Run actual T1 CPU smoke of the same script and attach its log before requesting compute.
- Coordinate with the lead to activate attn-0/1/2 in plan_v1.md and leave unused attention slots unrun. Candidate proposals do not authorize jobs.
- G6 needs final supported arm files plus exact code commit and effective resolution, not these design-only specs.

## Job request drafts and blockers

jobs/drafts/2026-11-04-attn-*.md are unsubmitted drafts following JOB_REQUEST.md. Each targets one arm/question. Complete owner/lead approval, executable command/config, staged input paths, agreed theta/norm epsilon/expert bias, training input identity, held-out hash/full G9 evidence, tokenizer/table identities, and same-script smoke log before moving a request to jobs/. Three seeds may be separate invocations within one approved arm request; obtain TSAI agreement on scheduling the 270-minute aggregate cap versus 90 minutes per invocation.

The runner must operate offline, write under ./out/, and return artifacts under 50 MB. Use --no-checkpoint only for permitted smoke checks; production training currently saves a large checkpoint, so an approved runner/export step must retain checkpoints outside the returned log bundle. That storage/return procedure is still unresolved. Do not submit the draft job until resolved.

Returned results should go to jobs/results/2026-11-04-attn-<n>/, one seed subfolder each containing metrics.jsonl, manifest.json, summary.json and losses.txt. Record BPB/seed spread in experiments/results_v1.md through the lead. No scores or logs are fabricated here.
