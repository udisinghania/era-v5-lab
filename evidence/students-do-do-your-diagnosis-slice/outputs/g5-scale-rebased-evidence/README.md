# Week 2 speedup draft on main `42100cb`

Apply `../g5-scale-speedup-draft-main-42100cb.patch` from a clean branch based on `42100cb`. This is the combined draft for that base. The earlier patch targets the pre-#382 tree.

The draft reuses the merged #382 scored-token loss and its tests. `--scale-prototype` enables the remaining experimental execution changes. Pass `--trim-padding` separately to test per-microbatch training trim. With neither flag, MTP-off runs still use #382's scored-token loss.

The earlier padding-only A/B used T2 Muon, sequence length 2,048, batch 4, microbatch 1, seed 1234, and BF16 on the local RTX 3070. Steps 4–8 moved from 40,960 processed backbone positions to 24,510 at the same scored targets and bytes. Median step times were 5.756 s with fixed-width batches and 5.660 s and 5.939 s in the trimmed runs. The trimmed loss traces matched byte for byte. Timing varied across runs, so trimming is opt-in.

The rebased run directories contain three-step CUDA smoke evidence at context 256 for the default path, the prototype, and two runs with both prototype and trim enabled. The full G5 suite passed 119 tests. The patch remains a draft while the #441 and TSAI integration decisions are pending.
