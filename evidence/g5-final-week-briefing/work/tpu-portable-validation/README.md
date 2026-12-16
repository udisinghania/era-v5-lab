# G5 growth: first real dense source on Kaggle

Attach g5-growth-kaggle.zip as a private Kaggle dataset and import the notebook.
The notebook verifies the package, tests checkpoint restore on the target environment,
freezes inputs/configuration there, runs 12 source updates, then resumes the SAME source.
Choose seed 1234 first; 1235 is the second required paired seed. Only dense source runs automatically.

Prepared pool: 128,076,167 content tokens + 155,166 EOS targets; 155,166 documents.
Official full heldout_v1 (15 slices), approved v2 clearance inherited from the exact source shards.
52.63M dense model, sequence 2048, batch 2, microbatch 1; existing lab KAS model and Muon/AdamW policy.
Compute bf16; resident parameters, gradients and momentum FP32. No fp16 fallback.

GPU REQUIREMENT: native bf16, NVIDIA compute capability >=8.0. T4/P100 do not meet this
existing trainer requirement. The notebook stops explicitly on incompatible hardware.

SAVE run-state/ AND generated teams/05-architecture/configs/arms/study-g5-growth-kaggle-v1/
and configs/runtime-study-g5-growth-kaggle-v1.yaml before ending a Kaggle session.
Restore the complete g5-growth directory at the SAME absolute path and same Torch version.
Kaggle working storage alone is not a durable backup. Re-running the training cell resumes
the committed checkpoint; do not refreeze or rerun readiness into frozen evidence paths.

Every source has at least 100M scored loss targets including EOS (rounding to full batches).
The candidate graph is declared for later comparisons; no candidate is an established winner.
Local probes are engineering evidence, not a trained source or quality result.
Full heldout evaluation is retained at scheduled checkpoints and stage completion;
untrained dense initial evaluation is skipped as declared in the protocol.

Still to deliver after source training: matched recovery/depth/expert comparisons,
learning-rate-reset comparisons, per-stage kill/resume evidence, router-window integration,
and final recipes/eight-GPU feasibility for both target models. The Team7 fix is local.
No Kaggle upload, PR change or team message was performed.
