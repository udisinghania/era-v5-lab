# Local T2 timing
Checkout HEAD 71bc0fb. Source scripts and configs read from the checkout. No checkout files edited.
RTX 3070 Laptop GPU (8 GiB, Windows WDDM), PyTorch 2.5.1, CUDA BF16, seed 1234.
T2 context 2048, global batch 8, microbatch 1. Three steps with initial/final evaluation of a small synthetic holdout. No checkpoints.
Local tokenizer v0 and matching rebuilt P32 v0 table. Synthetic long numeric documents. The TSAI-staged EXP-1 bundle and resolution_fast were not found locally. Timing only; the loss/BPB values are not experiment results.

From the repository root, stage equivalent data/tokenizer/table locally, use each of the ten arm configs, and choose a fresh output directory:
python teams/05-architecture/harness/train_week2.py --config teams/05-architecture/configs/arms/ARM.yaml --runtime teams/05-architecture/configs/runtime.yaml --tokenizer INPUTS/tokenizer_v0.json --byte-table INPUTS/raw_table_v0_P32.npz --train-data INPUTS/train.jsonl --heldout-data INPUTS/heldout.jsonl --device cuda --lr 0.001 --seed 1234 --out OUT/ARM --smoke --smoke-steps 3 --no-checkpoint

Use perf/step_ms from metrics.jsonl for per-step measurements. It includes the optimizer and finite checks and excludes evaluation. gpu_alloc_gb is sampled after the step, not peak memory. Three steps are enough to flag arm-specific failures or timing differences, not to size a production run by extrapolating across GPUs.
