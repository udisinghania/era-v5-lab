# PR #536 matched Gate 2 A/B handoff

The runner compares #536 at `338852b` with all switches off (merged #521 execution path) to each variant separately. The matrix runs consolidated checks, sparse experts, automatic global SDPA, and forced FlashAttention. Padding trim and the combined variant are outside the lead's requested matrix.

For a worker starting from merged #521 at `6614178`, use `../g5-536-merged-521-harness-overlay.patch`. Applying it to that base reproduces both #536 harness files exactly. A checkout of #536 at `338852b` already has those harness changes. The separate `../g5-536-official-ab-update.patch` applies to #536 and adds the two job files and the update to the results note.

The runner uses the same trainer, inputs, and configuration for every variant. It compares step IDs and per-step workload, reports baseline median step time divided by each variant's median, and saves the exact commands, manifests, timing rows, peak allocation and trace/hash comparisons. It refuses a timed-out run and records command failures.

`job-request.md` contains the proposed command with TSAI's input staging convention. The official run still needs TSAI's exact Gate 2 runtime, resolution, data bundle, and target GPU. If TSAI asks for a job PR, submit the draft and runner together with the local smoke evidence. The official results should go into `teams/05-architecture/results/gate2_speedup_ab.md` and the discussion on #536.

`local-smoke/` uses fixture data, context 256, BF16, seed 1234, global batch 8, and microbatch 2 on the RTX 3070 Laptop GPU. The matrix has five steps per variant and measures steps 3–5. The local PyTorch build lacks FlashAttention, so the local screen requests automatic SDPA only. These runs validate the harness and runner. The official medians and ratios are pending.
