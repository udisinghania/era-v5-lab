# Midpoint reversibility: explicit pending contract

The instructor accepted G6's architecture direction that included midpoint reversibility. The exact update equations, state partition, inverse and backward implementation have not been supplied. This release records the direction without substituting additive coupling, activation checkpointing or a remembered V4 recipe for the missing contract.

- `model.residual: standard` is the current executable residual path.
- `reversibility.enabled: false` prevents an unverified runtime selection.
- `reversibility.method: midpoint` records the production experiment target; `tiny_moe.yaml` explicitly overrides it to `none`.
- `contract_status` and `equations_ref` make the missing delivery visible and non-empty.
- `segment_layers: 1` is a provisional boundary unit, not an approved model size.
- RNG replay must preserve the same stochastic decisions; router load counts and bias updates must occur once per optimizer update.
- FP32 reconstruction and gradient tolerances are provisional G5 acceptance bars (rtol1e-5, atol1e-6), subject to G6 agreement.

The config checker validates the contract fields. `--require-executable` rejects enabled midpoint, and Model construction raises NotImplementedError before loading assets or running standard blocks. There is no silent fallback. Existing `distributed.activation_checkpointing` is a separate expert-FFN recomputation feature and does not provide reversible inversion.

Before enabling: agree exact forward/inverse/backward equations; define state partition and boundaries; compare reconstructed states and all parameter/input gradients to an independent ordinary-autograd reference; verify masking/RoPE/KV-sharing compatibility; prevent repeated controller updates/XAI collection; verify RNG and checkpoint replay; then measure peak activation memory and end-to-end training time with G6. The new blocked REV-1 experiment records quantitative pass bars and estimated GPU hours.

The pre-update ZIP remains at outputs/team5-unified-master-before-reversibility.zip. Its full82-test and30-step CPU/CUDA proof belongs to that earlier source snapshot. This config/guard update has focused regression verification recorded separately; older full-run source hashes are not advertised as hashes of the modified files. Previously saved master checkpoints require the matching source/config snapshot. The separate Kaggle100M bundle is unchanged.
