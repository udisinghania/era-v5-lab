from pathlib import Path
T=Path('outputs/g5-nov1-deliverables/teams/05-architecture')
(T/'experiments/plan_v1.md').write_text('''# G5 Week 2 experiment plan v1 — proposal for approval

Prepared 31 Oct 2026 for the 1 Nov 23:59 IST planning handover. Owner names are
unassigned; the lead must assign them. No experiments or approvals are claimed.
Sources: instructor Week-2 note supplied 31 Oct; G4 output_shape.md draft 27 Oct
from inspected lab snapshot de291475. All budgets and non-mandated numeric
choices below are G5 draft proposals, not instructor requirements or results.

## Scope and decision process

Primary endpoint: fixed-holdout next-token bits per UTF-8 byte (BPB), lower is
better. Training loss/auxiliary losses are not substitutes. EXP-4 is Week 3.
T1 is for correctness and the five-value LR sweep; T2 is the main ablation size;
T3 confirms at most one winner. Do not start T3 before a justified selection.

Use tokenizer v0 with vocabulary 131072; G4 raw byte table; tied baseline
embeddings; one shared expert; top-2; GQA/RoPE; SwiGLU. Concrete prescribed
profiles are in configs/week2/profiles. T1: 256/6L/4Q/2KV/8E/512FF/1024ctx;
T2: 512/8L/8Q/2KV/16E/768FF/2048ctx;
T3: 640/10L/10Q/2KV/16E/896FF/2048ctx. Actual parameters must be reported;
56M/233M/386M are supplied approximate labels, not targets for resizing.

## Readiness: these are arm specifications, not runnable training files

Week-1 train.py consumes a different schema and lacks the required backbone.
Do not pass these files to it. configs/week2/manifest.json describes explicit
common -> profile -> arm.overrides merging; seed is selected from each arm's list.
G6 may inspect configurations now; G5 must supply a shared factory or validated
translation and resolved config hash before performance comparisons are valid.
See docs/g6_handover_v1.md. All arms are blocked until shared prerequisites pass.

Prerequisites: named owners; agreed baseline/head tying; tokenizer v0 and special
IDs pinned; G4 byte-table version/hash verified; model correctness; heldout and G9
zero-match report; scorer byte policy; G8 logger integration; hardware timing.
Also resolve the unspecified dense-FFN policy, routing details, optimizer/schedule,
precision, MTP objective and approved implementation before runs. Draft defaults
are visible in common.yaml. MTP is proposed OFF for this new experiment baseline,
not silently disabled in the accepted Week-1 harness. Lead approval is required.

## Common protocol (proposed)

- T1 LR arms: 2,097,152 input tokens, 256 updates, seed 1234, max 0.5 wall hours
  per arm on one GPU. A one-seed sweep is screening, not statistical superiority.
- T2: 8,388,608 input tokens, 1024 updates, paired seeds 1234 and 5678, max
  3 wall hours per seed on one GPU. Fix train token order across paired arms.
- Global input tokens/update = 8192, microbatch 1, world size 1: accumulation
  8 at T1 and 4 at T2/T3. Report scored target tokens separately. Match boundaries,
  batch semantics, data and evaluation; timed-out/incomplete arms are not compared
  against full-budget arms as if matched. Do not silently reduce context or widths.
- Fixed heldout evaluated at start/end and periodically, excluding all auxiliary
  training objectives. Sum NLL and bytes, never average batch BPB ratios.
- Proposal: full-document teacher forcing, no cross-document next-token targets;
  exclude structural tokens/padding; omit the first real token's NLL AND its exact
  byte contribution when no agreed BOS prediction exists. Token-byte accounting
  must use the tokenizer/G4 byte mapping, not lossy per-token Unicode decoding.
  The data/evaluation owner must approve and test this policy before execution.
- Cross-entropy uses FP32 logits/loss and router is FP32. Initial compute profile
  is FP32 for correctness; any BF16 main-run profile must be approved, tested and
  applied to all compared arms consistently before starting. No silent fallback.
- Keep a complete manifest: code commit/dirty diff, resolved config/hash, seed,
  data/tokenizer/table/holdout/fingerprint hashes, precision, device count/model,
  package versions, actual parameter count, objective and elapsed/GPU hours.
- Baseline artifacts may be reused only if ALL identities/budgets match. EXP-1
  winner is injected by a sourced resolution override into every eligible T2 arm;
  don't edit some arms only. The draft LR is the middle sweep value, not a winner.

## Pass bars and seed spread (proposed, approve before results)

All arms: zero nonfinite losses/gradients/parameters, no token/table mismatch,
correct BPB denominator, zero heldout matches, and full budget within the time cap.
Let R be max(BPB)-min(BPB) across seeds for an arm. A quality winner requires
paired improvement in BOTH seeds and mean improvement > max(0.005 BPB, R_control,
R_candidate). Two seeds give a rough spread, not a confidence interval.
A resource winner requires >=15% lower measured peak allocated memory OR >=10%
lower G6 step time, mean BPB regression <=0.005 and no paired-seed regression
>0.01 BPB. These are proposed engineering thresholds, not established science.
Do not call a quality winner based only on the resource bar. Inconclusive is valid.

## Arms and budgets

| Experiment / owner | Hypothesis and config difference | Size / seeds | Primary; secondary metrics | Quantitative pass bar | Max wall time / GPU-hours |
|---|---|---|---|---|---|
| EXP-1 / assign owner + 5 rotation members | Sweep peak_lr = 1e-4, 1.778279410e-4, 3.162277660e-4, 5.623413252e-4, 1e-3; everything else fixed | T1 / 1 each | val/bpb; train/ce_loss, stability/nonfinite_count | Complete stable arm; final val/bpb below its initial value; select lowest final BPB among eligible arms, tie within 0.005 -> lower LR; retain all curves | 0.5 h x 5 x 1 GPU = 2.5 GPU-h |
| BASE / harness owner | One shared reference for matching comparisons | T2 / 2 | val/bpb; perf/step_ms, memory/peak_allocated_bytes | Shared gates; not itself evidence of an architectural win | 3 h/seed, 6 GPU-h |
| EXP-2 / assign owner | AdamW baseline vs muon_adamw_hybrid; preserve explicit parameter ownership | T2 / 2 per arm | val/bpb; perf/step_ms, memory/peak_allocated_bytes, stability/nonfinite_count | Quality or resource bar above; optimizer LR conventions/group ownership approved first | 3 h/seed; 12 GPU-h gross, 6 incremental if BASE reusable |
| EXP-3a / assign owner | 16 -> 8 routed experts; shared=1, expert width/top-k fixed | T2 / 2 per arm | val/bpb; parameters/total, perf/step_ms, memory/peak_allocated_bytes, moe/expert_load | Quality or resource bar; report changed capacity/parameters, not a matched-parameter claim | 3 h/seed; 12 gross, 6 incremental |
| EXP-3b / same owner | Shared expert 1 -> 0; routed=16 and other settings fixed | T2 / 2 per arm | val/bpb; parameters/total, perf/step_ms, memory/peak_allocated_bytes, moe/expert_load | Quality or resource bar; separate one-variable comparison, not combined with EXP-3a | 3 h/seed; 12 gross, 6 incremental |
| ATTENTION / assign owner | All-global GQA vs local/global windows 512 and 1024; see note | T2 / 2 each | val/bpb; perf/step_ms, memory/peak_allocated_bytes, attention/kv_cache_bytes_per_token | Quality or resource bar; causal/window-mask tests pass; cache estimate labelled, not measured unless implemented | 3 h/seed; 18 gross, 12 incremental |
| EXP-5 / proposed owner to confirm | Tied dense baseline vs G4-approved KE2 head; head equations/tying are a mandatory design dependency | T2 / 2 per arm | val/bpb; parameters/total, perf/step_ms, memory/peak_allocated_bytes | Quality or resource bar; head output/gradient tests pass; valid full-vocabulary likelihood | 3 h/seed; 12 gross, 6 incremental |
| CONFIRM / lead selects one winner | T3 control and chosen winner with the same winning diff | T3 / 2 per arm | val/bpb; perf/step_ms, memory/peak_allocated_bytes | Quality winner must meet spread rule again; resource winner must meet resource bar again | 3 h/seed x 4 launches = 12 GPU-h optional |

Main unique T2 budget is 7 configurations x 2 seeds x 3 h = 42 GPU-h, NOT the
sum of gross rows (which repeats BASE). Add LR 2.5, optional T3 12 and a proposed
1 GPU-h total correctness allowance: maximum proposal 57.5 GPU-h on one-GPU jobs.
Caps include startup/evaluation/checkpoints; these are uncalibrated ceilings, not
performance predictions or compute grants. CPU checks use CPU-hours, not GPU-hours.
If more than one GPU is requested, multiply wall time by devices and obtain approval.
If calibration exceeds available compute, negotiate a revised protocol BEFORE
launching comparisons; do not hide partial budgets or omit seeds retrospectively.

## EXP-2 contract before request

Specify the Muon implementation/version, matrix eligibility, LR convention and
required momentum settings. AdamW owns embedding/projection/head/norm/bias per
instructor clarification; explicitly resolve router ownership with G5/G6. Compare
an approved optimizer recipe; it is not a theorem that equal numeric LRs yield a
fair tuned-optimizer comparison. Submit a bounded LR-calibration proposal if needed.

## EXP-5 contract before request

G4 code vectors are raw width 256*P (P32 ->8192), then projected to d_model.
That raw dimension is NOT the transformer width. Define the input embedding and
both logit equations, shared parameters, biases/normalization, gradient path,
parameter accounting and any caching. A nearest-code decoder is not automatically
a trainable softmax head. Confirm how each arm relates to tied baseline embeddings.
If the two formulations are algebraically equivalent, first demonstrate equivalent
logits/gradients; don't claim a novel quality comparison without an actual difference.
No EXP5-KE2 runtime is implemented or implied by its config label.

## Schedule / handovers

| Due 23:59 IST | Owner | Evidence |
|---|---|---|
| Sun 1 Nov | Lead + owners | This plan, attention note, arm-config handover to G6; record acknowledgement |
| Mon 2 Nov | Harness/data owners | T1/T2/T3 supported, v0/table/logger integrated; fixed holdout checked against G9; results/heldout_v1.sha256 plus full zero-match report |
| Tue 3 Nov | EXP-1 + rotation | One config and loss/eval curve per arm under experiments/exp1/<arm>/ |
| Wed 4 Nov | EXP-2/3/attention/5 owners | Validated root JOB_REQUEST.md-format requests with CPU/Colab log; G4 EXP-5 agreement |
| Thu 5-Wed 11 Nov | TSAI only | Student break; TSAI runs approved requests; no student work scheduled |
| Thu 12 Nov | All owners | Returned-log audit; results_v1.md BPB and seed spread; proposed config/decisions |
| Fri 13 Nov | Lead + EXP-5/G6 | Final config/decisions, EXP-5 result to G4; receive G6 times |
| Sat 14 Nov | TSAI | Gate 2/sign config v1; tokenizer freezes, Week-2 comparisons remain v0 |

Missing result on 12 Nov: keep the config_v0 default, per instructor. If that
setting is null/open or absent, flag it for TSAI resolution rather than inventing
a fallback or calling a provisional value approved. No TSAI plan approval claimed.
''',encoding='utf8')
(T/'docs/attention_candidates.md').write_text('''# Attention candidates — Week 2 draft (three arms)

Due 1 Nov 23:59 IST. Owner: lead to assign. Based on the instructor Week-2 note;
local/global patterns below are G5 proposals, not a mandated architecture.
All arms preserve GQA, RoPE, head dimensions, model size and token budget.
This deliberately excludes MLA/differential attention to keep the first comparison bounded.

| Arm | Layer pattern (1-based indexing) | Window | Position method | Reason |
|---|---|---|---|---|
| T2-BASE | Global in every layer | No local window; full causal 2048 context | RoPE, theta 10000 proposed | Reference with full-context access |
| ATTN-W512 | Local, local, local, global repeated; global layers 4 and 8 | Local: current token plus up to 511 previous tokens | Same RoPE theta and absolute sequence positions | Test whether shorter local work plus periodic global mixing preserves BPB |
| ATTN-W1024 | Same pattern; global layers 4 and 8 | Local: current token plus up to 1023 previous tokens | Same RoPE theta and absolute sequence positions | Isolate window-size trade-off relative to W512 |

T1 correctness uses its prescribed 1024 context and identical pattern rule: layer
4 is global. It does not supply the main architecture result. T3 confirmation
uses global layers 4 and 8 in 10 layers if a hybrid is selected. No extra sinks,
cross-layer KV sharing, position resets or RoPE scaling changes in these arms.
If document masking is used, intersect both local/global causal masks with the
same document and padding policy; 'global' does not mean attend across documents.

Correctness: future-token perturbation must not affect earlier outputs; local
layers cannot read keys outside the window; a window >= sequence length matches
the global reference for identical weights/masks; padding/document boundaries
are respected; gradients are finite and repeated executions reproducible.

Evaluation: paired seeds 1234/5678 at T2, same 8,388,608 input-token budget;
3 wall hours per seed on one GPU including evaluation. Primary val/bpb;
secondary perf/step_ms, memory/peak_allocated_bytes and optional labelled cache estimate.
Use the quantitative quality/resource bars in plan_v1.md, not training loss alone.

KV cache note: per-token FP32 K+V payload for a global layer is
2 KV heads * (64 K + 64 V) * 4 bytes = 1024 bytes; T2 all-global is 8192
bytes/token over 8 layers, excluding metadata/batch size. Hybrid local caches
cap with window size in an actual rolling-cache inference implementation.
A dense training mask alone neither proves faster execution nor reduces allocated
KV cache. G6 should report measured training timings separately from analytical
inference cache estimates; cache values are not new Week-2 requirements.

G6 receives common.yaml + t2.yaml + the two attention overrides and the baseline.
Shared model factory/translation remains pending; do not benchmark a different
backbone and attribute the result to these configs. See g6_handover_v1.md.
''',encoding='utf8')
(T/'docs/g6_handover_v1.md').write_text('''# G5 -> G6 arm configuration handover — 1 Nov draft

Status: reviewable specifications; NOT certified executable inputs to G6 or the
Week-1 G5 train.py. Sender/receiver names and receipt acknowledgement pending.

## Files

- configs/week2/common.yaml: explicit shared proposals/dependencies.
- configs/week2/profiles/t1.yaml, t2.yaml, t3.yaml: instructor fixed sizes.
- configs/week2/arms/*.yaml: five LR, common baseline, optimizer alternative,
  two separate expert comparisons, two attention alternatives, pending KE2 head,
  and T3 confirmation template.
- configs/week2/manifest.json: file index; explicit recursive merge order.

Resolve common -> selected profile -> arm.overrides; select seed from arm.seeds.
Unknown keys/shape mismatches must fail in the future runner, not be ignored.
The profile field in each arm identifies which profile to load; no magic YAML tags.

T2-BASE can serve EXP-2, EXP-3, attention and EXP-5 only if the entire resolved
baseline identity agrees (especially head tying, LR, precision and objective).
All head semantics are blocked pending G4/G5 agreement. T3 needs a matched
control AND selected winner; T3-CONFIRM alone is not a complete experiment.

## What G6 should inspect now

Confirm config-to-model field mapping, implementation support, device-memory
feasibility at full context, benchmark warm-up/repetition policy and step-time
scope. Identify unsupported fields instead of replacing them with G6 defaults.
Establish a shared model factory or an equivalence-tested adapter. G6's existing
LayerNorm/GELU/position-table implementation is not interchangeable with the
specified RMSNorm/SwiGLU/RoPE model without recording a different experiment.

## Requested timing result (13 Nov)

arm_id, seed, resolved config SHA256, code commit, model/factory identity, actual
parameters, GPU model/count, software, precision, microbatch/accumulation/global
tokens, warmup/measured steps, timing repetitions and dispersion. Report full
optimizer-step milliseconds (including accumulation) and a comparable token rate;
separate loading, forward, backward, optimizer, communication and checkpoint time.
Do not label a one-microbatch forward/backward as a full training step.

## Prerequisites before performance sign-off

Real v0/table verified; specified backbone correct; dense-reference versus dispatch
outputs/gradients checked; head contract agreed; logger/time overhead policy fixed;
full-context memory smoke log available. Collect G6's acknowledgement in the PR,
not fabricated in this draft. This handover introduces no new production sizes.
''',encoding='utf8')
print('Wrote planning and handover documents')
