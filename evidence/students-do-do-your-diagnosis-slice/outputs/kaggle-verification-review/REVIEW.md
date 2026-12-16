# Kaggle two-GPU DDP review — 25 October 2026

Both supplied archives were read directly; no uploaded code was executed and no new training launched.

## Verified repeatability

| Model | Parameters | Setup | Steps per run | Train traces | Validation traces |
|---|---:|---|---:|---|---|
| tiny_ddp | 18,744,960 | 2 x Tesla T4, DDP, FP32 | 20 | Byte-identical | Byte-identical |
| model100m_ddp | 100,686,720 | 2 x Tesla T4, DDP, FP32 | 20 | Byte-identical | Byte-identical |

Manifests are identical within each A/B pair. All reported training loss and throughput values are finite. The correctness report records eight passed tests, zero skipped. That report was generated before training; its historical NOT RUN scope does not override the actual completed DDP traces.

## Measurements

| Model | Training NTP start → end | Fixed-subset validation start → end | Targets per run | Aggregate targets/s A / B | Rank-0 peak allocated GiB |
|---|---|---|---:|---|---:|
| tiny_ddp | 11.8016 → 11.7237 | 11.8185 → 11.7521 | 7,962 | 2193.0 / 2266.8 | 0.541 |
| model100m_ddp | 11.8484 → 11.3214 | 11.8484 → 11.3993 | 15,989 | 854.4 / 857.8 | 2.964 |

Environment: Kaggle PyTorch 2.11.0+cu128, two Tesla T4 GPUs. Both configurations are short engineering checks, not full pretraining. Validation has 1,949 targets for tiny/context64 and 14,632 for 100M/context512; these are not comparable model-quality benchmarks because contexts and validation token sets differ. No single-GPU-versus-DDP equivalence has been established by these archives alone.

## DeepSpeed status

The provided traceback is only torchrun/subprocess exit status 1. Neither archive contains DeepSpeed runs or worker error logs. Therefore DeepSpeed remains FAILED / ROOT CAUSE UNKNOWN, not an established memory error, dependency error or MoE correctness failure. The notebook installs missing YAML/tokenizers only; verify whether DeepSpeed is installed/importable before changing model settings. If import works, capture the actual launcher/worker stdout+stderr to a file using a fresh output name and inspect the first worker traceback. Do not downgrade working PyTorch or change numerical settings speculatively.

## Evidence boundaries

These files establish same-setup 20-step two-GPU repeatability for the tiny and 100M-total MoE. They do not establish 500-step DDP stability, ZeRO-3 support, four-GPU support, full multilingual validation, target H100/B200 performance or checkpoint restore.
