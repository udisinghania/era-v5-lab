# V2 config choices and measured checks

Original submission and completed first sandbox were fingerprinted and remain unchanged. This is a separate research playground. Eight preflight tests and all three independent seed-1234 run pairs passed. Each run: 50 updates, FP32, batch4, context64, 10,301 valid training targets, RTX3070 Laptop; 32 fixed validation windows. No 100M or Kaggle run. Timing repeatability was NOT an acceptance bar here: observed laptop throughput varies between repeats, and these measurements do not establish G6's 5 percent timing gate. All 50 updates in each arm clipped at the unchanged provisional 0.5 threshold; review that threshold in a controlled follow-up.

| Arm | Parameters | Train NTP first -> last | Validation before -> after | Targets/s A / B | Repeat |
| --- | ---: | --- | --- | --- | --- |
| normal_mixed | 14,416,416 | 11.792806 -> 11.205458 | 11.786778 -> 11.255257 | 615 / 710 | Loss/validation/final tensors identical |
| normal_adamw | 14,416,416 | 11.792806 -> 11.116675 | 11.786778 -> 11.184629 | 836 / 775 | Loss/validation/final tensors identical |
| latent_mixed | 13,992,480 | 11.801413 -> 11.168349 | 11.812096 -> 11.252145 | 623 / 623 | Loss/validation/final tensors identical |

## What the comparisons establish

The normal-MoE mixed/AdamW-only pair changes optimizer policy with IDENTICAL model initialization, data and architecture. These short runs are stability/reproducibility observations, not a tuned optimizer comparison: the optimizer learning rates were not independently optimized. The latent variant changes expert width while retaining 8 routed/top2/1 shared; its parameter/compute budget differs, so it is not an iso-cost quality comparison.

Both optimizers have separate config sections and independent peak learning rates. One global gradient norm/clipping operation precedes both steps. The same WSD factor scales each peak rate; final rates in mixed runs are Muon 0.0002 and AdamW 0.00003. Embedding/head matrices and norm/bias parameters are reserved for AdamW. All other eligible internal 2D matrices use Muon. Named exhaustive/disjoint assignments are in run manifests. Norm gains remain trainable; norms/biases are excluded from decay.

Muon uses an own FP32 reference implementation of the PyTorch2.9 documented equations and original rectangular scaling on the existing torch2.5.1 environment. It is not the native torch optimizer, upstream BF16 implementation, or a fused performance implementation. A separate three-update test checked tall and wide matrices against an independently expressed FP64 polynomial reference. This is not the entire independent-reference output/gradient/precision suite requested of G6.

## Switchable versus open

Runnable config supports standard/latent MoE, expert topology, AdamW/mixed policy, MHA/GQA head layouts, attention gate, standard/additive-reversible residuals, stored/reconstruction backward where compatible, and constant/WSD scheduling. Changing config only works for implemented options; unknown or incompatible choices fail validation.

Every runnable setting has a default and source. Instructor evidence motivates the G6 topology/optimizer split. Numeric Muon hyperparameters, ordinary residual control, RMSNorm choice and toy widths are Team5 hypotheses. Pre-LN specifies placement, not normalization type.

Midpoint remains OPEN, per user confirmation that equations are not available. The runnable default uses ordinary residuals explicitly; additive reversible coupling remains an alternative, not a substitute called midpoint. benchmark_contract.json records desired midpoint and unresolved normalization/error/timing protocol. Its audit intentionally reports open values. No midpoint training is claimed.

## More extracted from instructor clarification

- Correctness reference dtype and output/gradient requirements belong to the benchmark contract, with separate FP32/BF16/FP8 tolerance fields. FP8 tolerance and relative-error definition remain unset.
- Timing scope: whole step, data/forward/backward/optimizer and whole blocks have the 5 percent repeat-baseline rule; internal parts are reported without it.
- Two optimizers imply reporting Muon time, AdamW time and global clipping, plus the combined section; that breakdown is a Team5 integration deduction.
- Add expert all-to-all communication and checkpoint-save time; no EP means communication is not exercised, rather than a fabricated benchmark.
- Clarify timing warmup/repeats/statistic, CUDA timing protocol and checkpoint inclusion with G6. These remain open and perfkit remains G6 work.

## Existing suggestion coverage

The pasted response was already substantially represented in v1: explicit attention/norm/activation/input/head/loss, decay grouping, schedule, router settings and diagnostics. V2 adds genuine optimizer selection and standard residuals. It does not implement all future techniques as unchecked flags. BF16/FP8, other norm/head/attention algorithms, production timers and midpoint remain future work with clear source/contracts.

## Reading order

1. reports/resolved_config_for_reading.json for plain values.
2. configs/config.json for the same values with source entries.
3. benchmark_contract.json for deliberately open handoff requirements.
4. harness/check_config.py and harness/optimizers.py for validation/parameter assignment.
5. reports/results.json and runs/* for exact evidence.
