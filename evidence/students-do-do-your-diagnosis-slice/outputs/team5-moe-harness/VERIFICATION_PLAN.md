# Independent backend verification

25 October 2026. Commands prepared only; no additional training launched by this plan.

## What is independent

The tiny dimensions (2 layers / 128 hidden / 4 experts / top-1) were inspired by the colleague's reported design and are explicitly attributed in config sources. Implementation was authored in this workspace, with the official Kronecker library retained under its licence. Exact ByteLevel buffers, document-bounded loading, token-normalized training, metrics and tests are implemented here. Data is the separately prepared multilingual pilot, not XNLI test. Local tiny_gpu_a/b traces are their own recorded evidence, not the quoted XNLI results. No claim is made that this baseline architecture is a novel invention.

The 100M target is configs/config_100m.yaml (100,686,720 TOTAL parameters). Backend testing starts with the tiny control so failures are quick to debug. Changing model dimensions merely to look different is unnecessary; design changes should answer a testable question.

## Two different checks

1. Same setup repeated twice: compare_runs.py requires compatible recorded settings and byte-identical loss and validation traces. This is the repeatability requirement.
2. Different setups: compare using --cross-setup --atol 1e-5. Exact agreement is not promised. An excessive difference needs inspection of global batch, data order, token denominators, precision and framework behavior. Do not conceal a mismatch by changing the tolerance after seeing it without documenting why.

Use configs/verification_v0.yaml for EVERY new backend pair below. It uses 20 updates, context 64, FP32, global batch 8, microbatch 1, evaluation every 5 steps. Thus it CANNOT be compared to the existing 500-step/context-128 runs as though the setups were controlled. Use a fresh GPU reference with this same config.

## Local PowerShell: CPU and one GPU

Run from the package folder:

```powershell
$pythonExe = 'C:\Users\udisi\Documents\Codex\2026-08-01\now\outputs\Assignment_6\.trainenv\Scripts\python.exe'
$verifyArgs = @('--config','configs/verification_v0.yaml','--data-dir','../team5-pilot-data-v0','--tokenizer','assets/tokenizer.json')

& $pythonExe run.py --train --device cpu --backend plain @verifyArgs --out runs/verify_cpu_a
& $pythonExe run.py --train --device cpu --backend plain @verifyArgs --out runs/verify_cpu_b
& $pythonExe compare_runs.py runs/verify_cpu_a runs/verify_cpu_b

& $pythonExe run.py --train --device cuda --backend plain @verifyArgs --out runs/verify_gpu_a
& $pythonExe run.py --train --device cuda --backend plain @verifyArgs --out runs/verify_gpu_b
& $pythonExe compare_runs.py runs/verify_gpu_a runs/verify_gpu_b

& $pythonExe compare_runs.py runs/verify_cpu_a runs/verify_gpu_a --cross-setup --atol 1e-5
```

## Kaggle Linux: single GPU and two-GPU DDP

First attach the harness/tokenizer and private pilot dataset. Install compatible packages in that session and record their actual versions. Copy the harness to a writable working directory if attached as read-only input. Define the actual DATA_DIR path rather than guessing Kaggle's mounted dataset name. From the harness folder in a shell:

```bash
DATA_DIR=/kaggle/input/REPLACE_WITH_ACTUAL_PILOT_DATA_DIRECTORY
python run.py --train --device cuda --backend plain --config configs/verification_v0.yaml --data-dir "$DATA_DIR" --tokenizer assets/tokenizer.json --out /kaggle/working/verify_single_a
python -m torch.distributed.run --standalone --nproc_per_node=2 run.py --train --device cuda --backend ddp --config configs/verification_v0.yaml --data-dir "$DATA_DIR" --tokenizer assets/tokenizer.json --out /kaggle/working/verify_ddp_a
python -m torch.distributed.run --standalone --nproc_per_node=2 run.py --train --device cuda --backend ddp --config configs/verification_v0.yaml --data-dir "$DATA_DIR" --tokenizer assets/tokenizer.json --out /kaggle/working/verify_ddp_b
python compare_runs.py /kaggle/working/verify_ddp_a /kaggle/working/verify_ddp_b
python compare_runs.py /kaggle/working/verify_single_a /kaggle/working/verify_ddp_a --cross-setup --atol 1e-5
```

Kaggle T4 x2 supports a two-GPU test, not four GPUs. Local RTX 3070 is one GPU: do not launch two GPU ranks against one device. For world size 2, global batch 8 and microbatch 1 produce four accumulation microsteps per optimizer update. Compare cross-framework setups on the SAME Kaggle hardware/environment first; a laptop-to-Kaggle comparison adds hardware changes.

## DeepSpeed ZeRO-3: experimental integration, not yet verified

Use Linux/CUDA, after DDP works. Install a compatible DeepSpeed version and verify installation with its environment report (ds_report). The code constructs ZeRO stage 3 with the same microbatch/effective-batch contract. This is not expert parallelism: expert weights are sharded as model state, not dispatched across an expert-parallel mesh. The sparse custom MoE/ZeRO combination may expose parameter-fetch or gradient integration issues; any such failure must be fixed before support is claimed.

```bash
python -m torch.distributed.run --standalone --nproc_per_node=2 run.py --train --device cuda --backend deepspeed --config configs/verification_v0.yaml --data-dir "$DATA_DIR" --tokenizer assets/tokenizer.json --out /kaggle/working/verify_zero3_a
python -m torch.distributed.run --standalone --nproc_per_node=2 run.py --train --device cuda --backend deepspeed --config configs/verification_v0.yaml --data-dir "$DATA_DIR" --tokenizer assets/tokenizer.json --out /kaggle/working/verify_zero3_b
python compare_runs.py /kaggle/working/verify_zero3_a /kaggle/working/verify_zero3_b
python compare_runs.py /kaggle/working/verify_ddp_a /kaggle/working/verify_zero3_a --cross-setup --atol 1e-5
```

Sources: https://docs.pytorch.org/docs/stable/elastic/run.html ; https://www.deepspeed.ai/tutorials/zero/ ; https://www.deepspeed.ai/docs/config-json/

## Evidence to keep

Each pair needs COMPLETED.json, both loss traces, metrics, source/data/tokenizer/environment manifests and comparison output. If any implementation changes, repeat every comparison affected by that change; do not mix old and new source versions. Passing a 20-step smoke check justifies a longer repeat, not an automatic claim that 500 steps or the 100M model passes. Hardware memory, validation quality, checkpoint restore and logger/alarm integration are separate checks.
