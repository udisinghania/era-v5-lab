# Separate architecture experiment: measured results

All six completed tiny runs passed the predeclared reproducibility and stability checks. Original submission integrity: 52 files unchanged. No 100M training was launched.

Each arm ran twice, independently initialized with seed 1234, on the same RTX 3070 Laptop GPU, PyTorch 2.5.1 / CUDA 12.1, FP32. Each run used 50 optimizer steps, batch 4, context 64 and 10,301 valid training targets. Validation used 32 fixed document windows (1,949 targets), not the full validation mixture.

| Arm | Total parameters | Train NTP: step 1 -> 50 | Held-out NTP: step 0 -> 50 | Targets/s A / B | Peak allocated GiB | Repeat check |
| --- | ---: | --- | --- | --- | --- | --- |
| Latent MoE + reconstructed reversible backward | 13,770,528 | 11.783291 -> 11.125077 | 11.806645 -> 11.266724 | 811 / 828 | 0.465 | Identical traces + final tensors |
| Full-width MoE + reconstructed reversible backward | 13,751,712 | 11.791370 -> 11.124715 | 11.784273 -> 11.197515 | 1102 / 1097 | 0.464 | Identical traces + final tensors |
| Latent MoE + stored-activation backward | 13,770,528 | 11.783291 -> 11.125077 | 11.806645 -> 11.266724 | 1087 / 1098 | 0.465 | Identical traces + final tensors |

## What changed and what it means

Kronecker-only inputs and exact Brahmic byte mapping were preserved. The runnable config adds a latent routed-expert path, one full-width shared expert, deterministic top-k dispatch, sigmoid-gated attention with shared K/V heads, two reversible residual streams and real reconstruction backward. Optimizer groups exclude norm scales/biases from decay; the short schedule uses 5 warmup updates and 10 linear-decay updates. Loss is exact chunked full-vocabulary CE; head chunks are recomputed for backward.

The main tiny model has 13,770,528 parameters, of which 12,582,912 are in the dense output classifier. Kronecker inputs do not remove that classifier.

All per-step loss values and held-out evaluation values match byte for byte WITHIN each repeated pair. Final tensor hashes also match. Comparisons BETWEEN architectures are descriptive: the initializations differ with module shapes, overheads differ, and this is one seed and very little data. A small loss difference does not establish that latent experts are better or worse.

## Reversibility evidence

The inverse test and intentionally broken-inverse sentinel passed. Reconstructed-versus-stored backward parameter gradients agreed to a maximum absolute error of 2.33e-09 on the CUDA correctness case. The CPU float64 maximum error was 6.94e-18. These are tested cases, not a guarantee at arbitrary depth.

Reconstruction versus stored-backward maximum training-trace loss difference after training: 7.54e-07; maximum validation-trace difference: 1.02e-07.

The separate four-block saved-tensor hook check recorded 1,544 elements for reconstruction and 954,644 for ordinary autograd. Those counts include saved parameter REFERENCES and are not unique allocated bytes or an end-to-end GPU memory saving percentage. The measured full-run peak is effectively identical for reconstruction and stored autograd (0.465 GiB), while reconstruction is slower in this reference. Therefore this run does NOT demonstrate an end-to-end memory or speed win. The measured full-run peak is effectively identical for reconstruction and stored autograd (0.465 GiB), while reconstruction is slower in this reference. Therefore this run does NOT demonstrate an end-to-end memory or speed win. Use the measured peak memory in the table for full-run memory. Short depth and the large head/optimizer/snapshot overhead limit the total benefit here. Reversibility trades recomputation for retained activations; it does not remove model or optimizer state.

## Diagnostics

Every completed run has finite loss, pre-clip gradient norms, update/weight ratios and final parameters. The report records clipping frequency and expert assignments. Top-k assignment counts were checked against valid target count times k for every layer at every update.

- Latent MoE + reconstructed reversible backward: gradient norm 1.0550 to 2.4391; clipped 50/50 updates; assignment counts [[5253, 5303, 4900, 5146], [4998, 5379, 4925, 5300]].
- Full-width MoE + reconstructed reversible backward: gradient norm 1.0389 to 2.5428; clipped 50/50 updates; assignment counts [[5067, 5234], [5285, 5016]].
- Latent MoE + stored-activation backward: gradient norm 1.0550 to 2.4391; clipped 50/50 updates; assignment counts [[5253, 5303, 4900, 5146], [4998, 5379, 4925, 5300]].

Every update was clipped because the provisional 0.5 threshold was below the measured 1.04-2.54 gradient norms. This is not by itself an instability diagnosis, but it makes the threshold a priority for a controlled follow-up. It was not retuned after seeing these results.

Every update was clipped because the provisional 0.5 threshold was below the measured 1.04-2.54 gradient norms. This is not by itself an instability diagnosis, but it makes the threshold a priority for a controlled follow-up. It was not retuned after seeing these results.

These routing counts diagnose utilization; they do not prove meaningful expert specialization. Timing includes Python dispatch, gradient reductions, parameter snapshots, update diagnostics and device synchronization, and excludes setup/evaluation/checkpoint writes. It is not an optimized kernel benchmark. Total completed-run training-step GPU time: 0.01743 GPU hours; process startup and input verification add wall time.

## Optional larger model

`configs/optional_100m_kaggle.json` instantiated on CPU with exactly 100,821,888 trainable parameters: 3,145,728 Kronecker projection, 47,344,512 body and 50,331,648 output head. No forward, optimizer update or 100M training was run. Its new custom backward has not been verified under Kaggle DDP. First repeat THIS tiny model on two GPUs, then measure the larger config.

## Remaining limits

- This is a supported subset of session/research mechanisms, not all modern architectures combined. Deferred mechanisms and original sources are in RESEARCH_AS_OF_2026-10-25.md.
- Model depth/width/context choices are Team 5 engineering hypotheses, not TSAI-approved final sizes. G4 KE2 and G8 integration remain outside this sandbox.
- FP32 reconstruction incurs roundoff. At depth, near routing ties, reconstruction can change selection; long/deep/FP16 cases need new correctness gates.
- No model quality, multilingual coverage, long-context capability, production throughput or NVIDIA-scale efficiency gain is established by 50 updates.
- `runs/failed_logging_integration_attempt` preserves an initial incomplete attempt that stopped because the logger read flush_every from the wrong config section. That lookup was corrected before all six successful runs; incomplete evidence is excluded.
- Original files were fingerprinted before and after; they are unchanged. The instructor-required YAML submission is not replaced by this JSON experiment.

## Files to inspect

- `configs/config.json` and `harness/check_config.py`: sources and schema.
- `harness/model.py`: actual mechanisms, including inverse/backward.
- `reports/results.json`: exact measurements and validation assertions.
- `reports/correctness.json`: 12 passed correctness checks.
- `runs/*/{manifest.json,loss_trace.jsonl,validation_trace.jsonl,metrics.jsonl,COMPLETED.json}`: environment, per-step evidence and final-state fingerprints.
- `runs/*/model_final.pt`: final model weights, only 50 updates, not a useful language-model checkpoint.
