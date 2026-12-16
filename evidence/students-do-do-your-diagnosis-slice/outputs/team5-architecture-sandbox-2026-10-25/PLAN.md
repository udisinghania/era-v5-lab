# Predeclared sandbox experiment plan - 25 October 2026

This is a separate research experiment, not the required YAML submission or TSAI approval. Fixed inputs: audited BrahmicTokenizer-131K artifact and existing mixed dataset; Kronecker-only input embeddings. No additional downloads or corpus changes.

Run scope: tiny width 96, two blocks, context 64, effective batch 4, FP32, 50 updates, seed 1234; RTX 3070 Laptop. This is an implementation smoke test, not a useful pretrained language model or a quality ranking.

| Arm | Change | Acceptance metric and pass bar | GPU-hour stop budget |
| --- | --- | --- | --- |
| L | Latent experts + reversible reconstruction, twice | Identical per-step training AND validation trace bytes; identical final tensor fingerprint; all finite; final held-out loss below initial; last-ten mean training loss below first-ten | 0.10 total for pair |
| M | Full-width experts instead of latent; twice | Same reproducibility/stability bars; descriptive loss/throughput/memory comparison only, no superiority claim | 0.10 total for pair |
| A | Same latent reversible equations with stored-activation autograd, twice | Same reproducibility/stability bars; direct gradient agreement with reconstruction within 2e-5 absolute/relative on CUDA in preflight; no requirement for byte equality BETWEEN different backward algorithms | 0.10 total for pair |

Preflight gates: strict JSON/source validation, inverse and broken-inverse sentinel, custom-versus-autograd input/parameter/aux gradients, slow MoE output/gradient reference, finite-difference router check, causal attention, exact chunked CE gradient check, norm exclusion and LR boundaries. No optimizer update until these pass.

Controls: same data order, tokenizer, valid-target denominator, global batch, seed, hardware, software and shared expert policy. The MoE comparison doubles expert count and top-k while halving latent width, preserving leading routed expert parameter/MAC terms. Projection/router overhead differs: NOT exact total-parameter, total-FLOP or communication-matched research. No expert parallel all-to-all is implemented. GQA uses one KV head here (the MQA limiting case).

Memory: report measured training-step peak allocated GPU memory. A saved-tensor hook check of the stack separately verifies that reconstruction retains fewer tensors. It includes tensor references, including weight references; do not call that number unique allocated bytes. The two-block short-context full run may show little overall memory difference because classifier/optimizer/diagnostic snapshots dominate.

Deferred: 100M Kaggle DDP, FP16 reconstruction, depth/length stress tests, GDN/Mamba/MLA/DSA, MTP, factored output, Muon, NVFP4, expert parallelism. No unsupported flags for these in runnable config. Add each through its own implemented and tested experiment.

Source provenance is attached to every JSON setting; papers motivate mechanisms, TEAM5 owns toy dimensions/composition/defaults. Instructor authority applies to seed/source/handoff requirements, not unapproved mechanisms. No V4 training recipe is used.
