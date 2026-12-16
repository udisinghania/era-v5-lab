# Attention candidates — Week 2 draft (three arms)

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
