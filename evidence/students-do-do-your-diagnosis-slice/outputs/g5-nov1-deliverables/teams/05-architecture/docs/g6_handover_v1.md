# G5 -> G6 arm configuration handover — 1 Nov draft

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
