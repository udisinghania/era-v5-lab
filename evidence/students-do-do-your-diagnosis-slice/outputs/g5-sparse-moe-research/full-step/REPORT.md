# Local full-trainer A/B: final #536 versus load-grouped sparse MoE

## Decision

Keep final #536's dense expert path. This pure-PyTorch research candidate is slower in the integrated workload: **854.66 ms -> 1335.22 ms**, a before/after ratio of **0.640x**. Candidate step time increased **56.23%**; a ratio below 1 is a regression. No change was made to the submission branch or reference harness.

## Matched setup

- Reference: checks-only #536 snapshot `7e2c4a0e3369ee52f4534a5ede1314101dc497d3`. Consolidated checks are on in both paths.
- GPU: RTX 3070 Laptop, 8 GiB. PyTorch 2.5.1 / CUDA 12.1, BF16 compute and FP32 router/CE.
- T2 width/depth/expert geometry: width 512, eight layers, eight query heads/two KV heads, 16 routed experts, top-2, one shared expert, SwiGLU width 768, vocabulary 131,072. Actual instantiated model: 237,052,416 parameters, with the existing dense untied head.
- **Context shortened to 512** for this laptop experiment; global batch 8 and microbatch 2. This is not the official context-2,048 T2 setting.
- Existing pilot dataset, deterministically sampled: 128 training documents and eight validation documents. Tokenizer v0 and its matching P32 raw byte table. This is not the official EXP-1 data bundle or heldout_v1.
- Same initialization seed 1234, sampler, inputs, optimizer groups, learning rates, padding, attention, evaluation, clipping and checks. Only routed-expert execution differs.
- Muon LR 0.01, AdamW-part LR 0.001; inherited test settings, not newly selected hyperparameters.
- Three separate process launches per path, all repeating seed 1234. 20 steps each, first five excluded. Run order alternates by pair. These are timing repeats, not three independent quality seeds.
- Each timing includes batch retrieval/device transfer, KE input projection, all transformer layers, scored vocabulary projection/CE, backward, clipping, checks and optimizer updates. Validation is outside the recorded training-step time.

## Timing results

| Path | Three run medians, ms | Median of run medians, ms |
| --- | --- | ---: |
| dense | 840.79, 854.66, 882.08 | 854.66 |
| bucketed | 1371.99, 1155.89, 1335.22 | 1335.22 |

The candidate was slower in every timing pair. Laptop temperature/clocks are not locked, so treat the precise ratio as local evidence, not a target-runner forecast. `results.json` includes all 15 post-warmup step samples per run. Reported allocated-memory values are post-update allocations, not comparable peak-memory measurements.

## Numerical and optimizer checks

- FP32 primitive outputs/input gradients/parameter gradients agree within the existing research tolerances, including padding and all-padding cases.
- CPU FP32 and GPU BF16 full-model numerical checks use a small two-layer fixture. Differences are measured, not silently declared equivalent.
- Given **identical supplied gradients**, dense and bucketed model parameterizations produce bit-identical AdamW/Muon parameters and optimizer states on CPU/CUDA. This includes an expert with existing momentum receiving zero gradients. Optimizer grouping and zero-versus-None behavior are preserved.
- With actual forward/backward gradients, different reduction orders cause trajectory drift. Maximum measured errors over four updates on the small fixture:

| Fixture | Gradient relative L2 | Parameter relative L2 | Update-from-initial relative L2 |
| --- | ---: | ---: | ---: |
| cpu / adamw | 1.71339e-07 | 1.56872e-08 | 7.22328e-07 |
| cpu / muon | 0.000528316 | 0.000916442 | 0.0266769 |
| cuda / adamw | 0.00298894 | 0.000558032 | 0.0574724 |
| cuda / muon | 0.00400466 | 0.00364609 | 0.274772 |

Muon and AdamW can amplify small gradient differences; do not describe this candidate as a bitwise-equivalent execution change. The update column measures differences relative to the update vector, not to the entire parameter vector. Formal G6 acceptance tolerances have not been applied to this experiment.

- In the full T2-width 20-step runs, maximum cross-path CE difference was **0.00251186 nats**. Final validation BPB differed by **0.00012471**. This tiny validation slice is an integration diagnostic, not quality evidence.
- Both paths independently produce byte-identical repeated loss traces and identical final model hashes across their three launches. Cross-path traces/hashes do **not** match.
- The real bucketed trainer checkpoint at step 10, resumed to step 20, matches its uninterrupted loss trace, total-loss trace and final model hash exactly. This exercises actual Muon/AdamW state, sampler and RNG restoration, not only the small fixture.
- All training loss and gradient-norm scalars are finite. Trainer post-update finite checks completed.
- The common 20-batch stream was rebuilt independently and its scored-token/byte counts match every recorded run. Batch content digest: `fce89e44f277d98dff8f93ae3750a1c4892c87d973e34fe02d15bc5d7a1493e5`.
- Reference Python source hashes remained unchanged. Experimental path and source hashes are bound into checkpoint identity to prevent accidental cross-path resume.

## Why the earlier layer benchmark did not predict the trainer result

The first benchmark used synthetic activations and 4,096 tokens per MoE call. This integrated experiment uses actual tokenized text and 1,024 input positions per microbatch call, including padding. There are **32 MoE calls per global step**. The first actual batch has **165 load groups** across those calls, rather than a single expert batch per layer.

Each candidate call reads counts to the CPU, creates load groups, stacks expert weights, performs several smaller batched GEMMs and dynamic-size selections, then restores route order. These operations occur in every layer and microbatch. They can outweigh the FLOPs saved. This is a mechanism-based explanation, not a profiler-derived attribution of the exact time spent in each operation. `initial_route_profile.json` is an offline first-batch census, not a final-routing profile.

## Reproduce

Run from the original workspace using its torch-enabled Python environment. Choose fresh output directories.

```powershell
$py = 'C:/Users/udisi/Documents/Codex/2026-08-01/now/outputs/Assignment_6/.trainenv/Scripts/python.exe'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& $py outputs/g5-sparse-moe-research/full-step/verify_integration.py --harness outputs/g5-536-checks-only/teams/05-architecture/harness --output outputs/g5-sparse-moe-research/full-step/numerical_checks_repeat.json
& $py outputs/g5-sparse-moe-research/full-step/run_ab.py --reference-team outputs/g5-536-checks-only/teams/05-architecture --pilot outputs/team5-pilot-tokenizer-v0-2026-11-01 --output outputs/g5-sparse-moe-research/full-step/t2-context512-repeat --steps 20 --seq-len 512 --repeats 3
& $py outputs/g5-sparse-moe-research/full-step/check_trainer_resume.py --experiment outputs/g5-sparse-moe-research/full-step/t2-context512-repeat
& $py outputs/g5-sparse-moe-research/full-step/profile_routes.py --experiment outputs/g5-sparse-moe-research/full-step/t2-context512-repeat --harness outputs/g5-536-checks-only/teams/05-architecture/harness
& $py outputs/g5-sparse-moe-research/full-step/summarize.py --experiment outputs/g5-sparse-moe-research/full-step/t2-context512-repeat --numerical outputs/g5-sparse-moe-research/full-step/numerical_checks_repeat.json
```

Per-run exact commands, logs, manifests, metrics and hexadecimal loss traces are in the experiment directory. The step-10 checkpoint is approximately 2.19 GB. No job request, branch update or PR was created.

## Next research direction

Do not promote this CPU-grouped fallback. A GPU grouped/ragged-GEMM backend with device-side dispatch is a separate candidate that needs its own implementation and matched full-step test. This result neither proves nor disproves its performance.
