# Config playground v2

This is a new, isolated version. The instructor submission and the completed first sandbox are preserved. Start with REPORT.md after the runs finish.

## Why this exists

The previous sandbox DID implement most of the pasted suggestions: explicit causal attention/RoPE/GQA, normalization/activation, exact-byte Kronecker inputs, output-head policy, valid-token loss, decay exclusions, WSD, top-k routing, diagnostics, and additive reversible reconstruction. It fixed AdamW and additive coupling. This version adds optimizer choice and ordinary residuals, and makes the instructor's G6 baseline topology explicit.

`configs/config.json` is the runnable, sourced tiny configuration: normal MoE, 8 routed experts, top2, 1 shared, Muon+AdamW, ordinary residuals. It is NOT claimed as a full reproduction of the instructor-accepted midpoint benchmark. Midpoint and norm-type agreement remain open in benchmark_contract.json. RMSNorm in the runnable control is a Team 5 hypothesis; Pre-LN only specifies placement.

## Source format

Every setting has `default` and `source` with identifiers/reason. `_sources` resolves identifiers to exact session PDF fingerprints, primary references, artifact identity or chat requirements. G6_INSTRUCTOR is used only for what the instructor actually specified. Toy dimensions, Muon learning rate, routing-weight details, numerical implementation and unresolved choices remain Team 5 decisions. Source presence is not proof of scientific support or approval.

## Supported choices

| Choice | Executable configuration | Status |
| --- | --- | --- |
| Expert space | model.moe_type = standard / latent | Implemented |
| Expert topology | experts, top_k, shared_experts, intermediate_size, latent_dim | Implemented with shape checks |
| Optimizer | optimizer.policy = adamw / muon_adamw | Implemented |
| AdamW settings | optimizer.adamw learning_rate, betas, eps, decay, exclusions | Implemented |
| Muon settings | optimizer.muon learning_rate, momentum, Nesterov, NS steps/epsilon, decay | Implemented FP32 reference; no native/fused claim |
| Residual | model.residual_type = standard / reversible | Implemented; reversible means additive coupling |
| Backward | autograd / reconstruct | Reconstruct requires additive reversible residuals |
| Attention heads | heads and kv_heads | MHA when equal; GQA when KV fewer; 1 KV is MQA |
| Attention gate | none / headwise_sigmoid | Implemented |
| Schedule | constant / warmup_stable_decay | Implemented |
| Tokenizer/input | Brahmic artifact + Kronecker dynamic exact-byte mapping | Fixed user constraint |
| Norm | RMSNorm with gains, pre-norm | Supported fixed reference; LayerNorm type is not selected by instructor's wording |
| Midpoint | Desired architecture in benchmark_contract.json | OPEN; training selection rejected, never silently replaced |
| BF16/FP8, EP/all-to-all, alternate attention/head/kernel mechanisms | G6 contract/future implementation | No pretend executable flags |

The preset files are complete configs to avoid hidden merge/override behavior. An ablation should differ in precisely the intended choices. Config validation rejects unsupported choices; a future module must be registered, implemented and checked before it can be selected.

## Optimizer assignment

For mixed policy, reserve ALL embedding and output-head parameters for AdamW, even though their matrices are 2D. Reserve norm scales and biases for AdamW too. Remaining internal 2D matrices go to Muon; every other trainable parameter goes to AdamW. Validate exactly-once assignment. Retain norm gains and exclude norm/bias from decay. Our interpretation assigns the Kronecker projection to the embedding group; document that boundary with G6.

Muon and AdamW have independent peak rates. Each receives the same WSD multiplier applied to its own peak. One global gradient clipping operation occurs before BOTH updates. Log both effective rates and named parameter assignments. Optimizer gradients here are FP32; our own NS implementation also uses FP32, differing from implementations that orthogonalize in BF16. Installed torch2.5.1 is preserved.

## Instructor contract extracted

benchmark_contract.json records desired architecture, dtype-specific independent-reference criteria and timing rules. It is a sourced handoff specification, NOT a training input or evidence that the timing framework exists. Unknown midpoint equations, normalization type, FP8 tolerance, relative-error definition and timing protocol are explicit nulls. User confirmed midpoint equations are not available.

Correctness needs independent FP64 outputs AND gradients with agreed relative-error definition, approximately 1e-5 FP32 / 1e-2 BF16, empirically justified FP8. Our optimizer polynomial check is useful preflight, not the entire G6 correctness matrix.

Timing applies the 5 percent repeat-baseline rule to blocks and listed step parts. Report internals without imposing that rule. Include all-to-all and checkpoint save time. Local/plain DDP does not exercise expert all-to-all; report N/A rather than invented communication measurements. G6 owns perfkit.

## Commands, from this directory

```text
python harness/check_config.py configs/config.json
python harness/check_contract.py benchmark_contract.json
python harness/train.py --config configs/config.json
```

The contract checker intentionally exits 1 while unresolved values remain. Training inspection without --train performs no training.

To train a fresh tiny pair, use explicit --train, CUDA device, config, external data/tokenizer paths and two fresh output directories, then compare them with harness/compare_runs.py. Each run records sources/code/config fingerprints, groups, diagnostics, weights and completion state. No automatic long run or 100M run.

Use PLAN.md for predeclared bars. Model changes are architecture experiments; sources/approval and measured correctness must accompany additions. The original required YAML submission remains separate.
