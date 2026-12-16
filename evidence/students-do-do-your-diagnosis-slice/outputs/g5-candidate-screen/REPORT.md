# G5 optimization candidate screen — 25 November 2026

Checkout: 821c82ad. RTX 3070 Laptop 8 GB, PyTorch 2.5.1.
Read-only inspection of D:/github_repos/era-v5-lab. All prototypes and results stay in this workspace; no production patch, commit or PR.

## Results

| Candidate | Local evidence | Decision |
|---|---|---|
| RoPE cos/sin cache | One attention layer, B2/T1024/D512, BF16 forward/backward. Final screen 8.290 -> 7.187 ms (1.154x). Outputs and input/parameter gradients bit-identical for this case. Previous screen about 1.10x, indicating timing variability. | Useful, but already covered by G6 pending step-caches work. Do not duplicate. Not a full-step speedup. |
| Eval correction dropout | Returns the exact input tensor/storage; consumes no RNG. | Already optimized. No candidate to implement. |
| Fixed KAS dtype caches | Full-vocab KAS head, width512, 32 hidden states, forward/backward. Final 7.625 -> 7.491 ms. Earlier screen about 1.003x; not a robust gain. Logits, loss and gradients bit-identical for the FP32 prototype. | Low priority; dtype/device/state invalidation and canonical float64 codec constraints cost more engineering than supported benefit. Never cache trainable projections across optimizer steps. |
| Eval head chunks | 1024 fixed synthetic hidden states, real KAS full vocabulary131072, width512, eval/no_grad. Smaller chunk128 outperformed current512. | Best independent follow-up to validate on target GPU. |

## Evaluation sweep

These times include head + existing token_nll, not the transformer or full heldout evaluation.
Three warmup iterations, three rounds of three measurements, CUDA synchronized at measurement boundaries.
Peak memory is incremental allocated memory during this isolated screen, not full-job memory.

| Head chunk | Median ms | Incremental peak MiB | Before/after vs512 |
|---|---:|---:|---:|
| 128 | 55.719 | 261.0 | 1.234x |
| 256 | 66.403 | 522.0 | 1.035x |
| 512 | 68.759 | 1044.0 | 1.000x |
| 1024 | 69.395 | 2088.0 | 0.991x |

Changing chunk size changes GEMM shapes and can change FP32 rounding: max per-token NLL difference in this fixture was 1.90734863e-06 nats. It is NOT bit-identical.

The actual evaluate() integration, with deterministic synthetic hidden-state lookup plus the real KAS head, preserved all 1024 scored tokens and 1024 raw bytes. BPB difference between128 and512 was 3.49339757e-08. This is a test fixture, not language-model quality evidence. Training code was not changed.

## Recommendation

Do not submit duplicate RoPE work or claim a KAS-constant speedup. A configurable evaluation-head chunk limit, retaining512 as default, is the strongest next investigation. Validate representative real-window distributions, full eval wall time/BPB, dense and KAS heads, target GPU memory, and interactions with Keshava's loss candidate. No target-GPU or end-to-end training speedup is established here.

## Reproduction

The standalone screen imports the unchanged local checkout and monkey-patches isolated objects only:

    python screen.py

Detailed measurements: results.json. Original execution output: screen.log.
