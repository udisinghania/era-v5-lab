# V2 predeclared plug-in checks

Isolated from the original submission AND the previous sandbox. Three pairs of independent seed-1234 FP32 local runs, 50 updates each, context 64, global batch 4. Budget 0.1 GPU hour per pair. No 100M run.

A: standard MoE 1 shared + top2/8 with mixed Muon/AdamW, ordinary residuals.
B: identical architecture, initialization and batches, AdamW-only optimizer control.
C: change expert space from full width 96 to latent width 48, preserving 1 shared + top2/8 and mixed optimizer. Not iso-parameter/FLOP; descriptive only.

Bars: every repeated training/validation trace byte-identical, final tensors identical, all finite, last-ten mean next-token loss below first-ten, final held-out loss below initial. No predeclared winner between arms. No post-result retuning.

Implemented separate Muon and AdamW peaks, shared WSD multiplier. Global clipping occurs ONCE across all parameters before either optimizer updates. Verify disjoint/exhaustive optimizer assignment. Muon is our FP32 reference implementation on installed torch2.5.1, following pinned API equations/original rectangular scaling; not native or fused Muon. Parameters and sources are explicit. Eight preflight checks include independent FP64 polynomial update reference.

Midpoint equations are unknown, as confirmed by user. Keep the benchmark contract open; selecting midpoint for training must fail. G6 correctness/timing policies are handoff data, not claims that perfkit or dtype tests have been implemented here.
