# Kaggle 99.1M MoE DDP pilot

Separate from the Week 1 handover. Actual model: **99,122,560 total trainable parameters**, not exactly 100M. BrahmicTokenizer-131K is bundled and fingerprinted. Kronecker reference v1 is vendored; this is not the pending G4 KE2 implementation. No V4 training recipe is imported.

Start with **KAGGLE_100M_DDP.ipynb**. Attach this bundle as a new private Kaggle Dataset and attach your existing team5 pilot data separately. Choose GPU T4 x2. The notebook finds the files, keeps Kaggle's installed CUDA/PyTorch, prints full failures, and starts no training until RUN_TRAINING=True.

## Concrete model and run

| Setting | Value |
|---|---|
| Total parameters | 99,122,560 |
| Kronecker projection / body / untied LM head | 3,145,728 / 45,645,184 / 50,331,648 |
| Layers / hidden / dense FFN width | 8 / 384 / 512 |
| GQA query heads / KV heads / QK and V dimension | 6 / 2 / 64 |
| Experts | 8 routed, top-2; 1 always-active shared; expert width 512 |
| Tokenizer | BrahmicTokenizer-131K, 131,072 tokens |
| Precision | FP32 weights, compute, router, loss; TF32 off |
| Optimizer | Muon internal matrices; AdamW embedding/head/router/norm/bias |
| Parallelism | 2 full model replicas with DDP; no expert sharding or ZeRO |
| Sequence / microbatch | 128 / 1 per GPU |
| Exact global targets/update | 512, 256 per GPU; accumulation adapts to short documents |
| Schedule | 200 updates, 20-update warmup; WSD; fixed sequence/theta control |
| Total scored training tokens | 102,400 for the 200-update pilot, not a full pretraining campaign |
| Default data scope | first 64 documents from each supplied train/validation source |
| Checkpoint cadence | every 25 updates and final/early-stop update; retain 2 numbered checkpoints + latest alias |

The corpus is tokenized deterministically; training and validation remain separate. EOS/BOS delimit documents and are excluded as prediction targets by this inherited objective. A long-run EOS-prediction decision remains open. The tiny fixture is only for wiring; real-data training loss is allowed to rise between updates.

DDP replicates all parameters on both GPUs. It does not combine their VRAM into a larger pool. Every rank gets disjoint window indices. Rank-local exact token budgets allow different microbatch counts: all except the last use `no_sync()`, and the final backward reduces all accumulated gradients. The objective is scaled by WORLD_SIZE/global_targets because DDP averages gradients. Router balance loss is token-weighted **per-rank** balance, not a global-batch Switch-loss reproduction. Router bias counts are globally summed once per optimizer update. Rank zero alone writes logs/checkpoints. Validation CE/PPL/BPB use global NLL/token/byte sums and exclude auxiliary losses.

## Bash commands (Kaggle terminal or ! notebook shell)

Run from the extracted folder. Replace the two data paths with actual files. Prefer `train.jsonl[.gz]` and `validation.jsonl[.gz]` from your existing dataset. Old .bin files without tokenizer sidecars are deliberately rejected. Never pass a directory containing both train and validation as the training source.

```bash
cd /kaggle/working/team5-kaggle-100m-ddp
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=1234
export OMP_NUM_THREADS=1

python harness/check_config.py --override configs/kaggle_100m.yaml
python harness/inspect_pilot.py \
  --data-path /kaggle/input/YOUR_DATASET/train.jsonl \
  --validation-data-path /kaggle/input/YOUR_DATASET/validation.jsonl

# Five optimizer updates of the actual 99.1M model. Saves a resumable checkpoint.
python -m torch.distributed.run --standalone --nproc_per_node=2 \
  harness/train_ddp.py --device cuda --seed 1234 \
  --data-path /kaggle/input/YOUR_DATASET/train.jsonl \
  --validation-data-path /kaggle/input/YOUR_DATASET/validation.jsonl \
  --out /kaggle/working/runs/smoke_a --stop-after 5

# Optional same-environment seed-repeat check: identical command, different output folder.
python -m torch.distributed.run --standalone --nproc_per_node=2 \
  harness/train_ddp.py --device cuda --seed 1234 \
  --data-path /kaggle/input/YOUR_DATASET/train.jsonl \
  --validation-data-path /kaggle/input/YOUR_DATASET/validation.jsonl \
  --out /kaggle/working/runs/smoke_b --stop-after 5

diff -u /kaggle/working/runs/smoke_a/loss.txt /kaggle/working/runs/smoke_b/loss.txt
diff -u /kaggle/working/runs/smoke_a/total_loss.txt /kaggle/working/runs/smoke_b/total_loss.txt

# Continue the first smoke to update 200; full schedule/config remain unchanged.
python -m torch.distributed.run --standalone --nproc_per_node=2 \
  harness/train_ddp.py --device cuda --seed 1234 \
  --data-path /kaggle/input/YOUR_DATASET/train.jsonl \
  --validation-data-path /kaggle/input/YOUR_DATASET/validation.jsonl \
  --resume /kaggle/working/runs/smoke_a/checkpoint.pt \
  --out /kaggle/working/runs/pilot_200
```

`loss.txt` contains global step CE, `total_loss.txt` includes auxiliaries, `metrics.jsonl` includes rank diagnostics, held-out PPL/BPB, measured step time and peak allocated memory, and `manifest.json` records actual dimensions, parameter count, corpus scope, hashes and environment. STEP timing includes backward synchronization/optimizer/router reduction, but excludes validation, checkpoint I/O, batch planning and some metric collectives. It is not end-to-end sustained throughput; use complete run wall time for quota planning.

## Use more data deliberately

`configs/kaggle_100m_full_data.yaml` ingests every document but still runs 200 updates. Select it with `--override` in a **new** run. Do not change overrides, world size, data, tokenizer, code or schedule while resuming: provenance checks reject those changes. To train more updates, create a fresh config with a planned training.steps and warmup/schedule, then launch a fresh run. This package does not claim 200 updates are sufficient to train a useful 100M language model.

## Verification and limitations

See evidence/parameter_count.json, evidence/real_data_slice.json, evidence/full_model_cuda_forward_backward.json and evidence/ddp_tests.txt. The actual 99.1M model passed real-data FP32 forward/backward on one local RTX 3070 Laptop GPU (8 GiB), with all gradients finite, and **zero optimizer steps**; this is not a T4 memory/performance measurement. The new DDP integration regression uses two CPU/Gloo processes and checks repeat traces, checkpoint resume, disjoint rank windows, unequal accumulation counts, global token accounting and equal rank weights. The count inspection instantiates the full 99.1M model without training. The real-data inspection validates only 64 documents from each local source, not all corpus quality/content.

CUDA/NCCL on Kaggle T4 x2 must still be verified by the five-update smoke. Reference attention and all-expert MoE are correctness paths; do not expect fused-kernel speed. Full-dataset mode builds a per-rank disk token cache and rechecks source hashes; startup/disk costs increase. BF16/FP16/FP8, DeepSpeed, ZeRO, EP/TP/CP, fast sparse dispatch and distributed online excess-loss mixing are not implemented. SAE probes and logit lens remain optional; the latter is off for the pilot. Existing source suite tests remain in tests/, with historical notes in README_REFERENCE.md/AUDIT_REFERENCE.md; historical test counts are not new Kaggle results.

Full checkpoints contain model + optimizers and can exceed 1 GB; periodic retention is bounded. Download the checkpoint if you want to continue in the same environment. Exact resume is only promised within identical hardware/software/config/data and two ranks; no cross-environment guarantee.

## Short shell launcher

After extracting the bundle into /kaggle/working, the same operations are available as:

```bash
export TRAIN_PATH=/absolute/kaggle/path/train.jsonl
export VAL_PATH=/absolute/kaggle/path/validation.jsonl
bash /kaggle/working/team5-kaggle-100m-ddp/run_kaggle.sh check
bash /kaggle/working/team5-kaggle-100m-ddp/run_kaggle.sh smoke
bash /kaggle/working/team5-kaggle-100m-ddp/run_kaggle.sh repeat
bash /kaggle/working/team5-kaggle-100m-ddp/run_kaggle.sh resume
```

Use the notebook if you want automatic dataset path discovery, full saved logs, and explicit training switches. The shell launcher starts training immediately for smoke/repeat/resume. The profile `kaggle_100m_pilot` is explicitly experimental; it is distinct from both `tiny_reference` and pending production.
