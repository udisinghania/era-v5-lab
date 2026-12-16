# G5 scale prototype verification

The local branch `g5/scale-prototype` is in `outputs/g5-scale-prototype`. Its base is local `main` at `3af7741`. The patch passes `git apply --check` against that tree and the local `upstream/main` snapshot at `9da1e35`.

## Reproduce the CUDA comparison

Run from the Codex workspace in PowerShell. Use fresh output paths on each repeat.

```powershell
$repo = 'outputs/g5-scale-prototype'
$g5 = "$repo/teams/05-architecture"
$assets = 'outputs/team5-pilot-tokenizer-v0-2026-11-01/artifacts'
$data = 'outputs/g5-t2-local-timing-2026-11-12'
$py = 'C:/Users/udisi/Documents/Codex/2026-08-01/now/outputs/Assignment_6/.trainenv/Scripts/python.exe'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$common = @(
    "$g5/harness/train_week2.py", '--config', "$g5/configs/arms/exp2_muon.yaml",
    '--tokenizer', "$assets/tokenizer_v0.json", '--byte-table', "$assets/raw_table_v0_P32.npz",
    '--train-data', "$data/train.jsonl", '--heldout-data', "$data/heldout.jsonl",
    '--device', 'cuda', '--seed', '1234', '--smoke', '--smoke-steps', '12',
    '--smoke-seq-len', '256', '--smoke-batch-size', '4', '--smoke-micro-batch-size', '2',
    '--no-checkpoint'
)
& $py @common --out outputs/g5-scale-evidence/recheck/reference
& $py @common --out outputs/g5-scale-evidence/recheck/prototype --scale-prototype
& $py @common --out outputs/g5-scale-evidence/recheck/prototype-repeat --scale-prototype
Get-FileHash outputs/g5-scale-evidence/recheck/prototype/losses.txt, outputs/g5-scale-evidence/recheck/prototype-repeat/losses.txt
```

## Observed results

RTX 3070 Laptop GPU, 8 GiB, PyTorch 2.5.1, CUDA BF16 autocast. Same T2 Muon dimensions, inputs, seed, and global/microbatch sizes. Sequence length was reduced from 2048 to 256 for this smoke. Median excludes the first three steps and uses the trainer's `perf/step_ms` metric.

| Run | Median step (ms) | Train CE first → last | Final smoke BPB |
| --- | ---: | --- | ---: |
| Reference | 1021.7 | 11.80086 → 5.43409 | 3.309670 |
| Prototype | 491.7 | 11.80098 → 5.43476 | 3.309976 |
| Prototype repeat | 435.9 | 11.80098 → 5.43476 | 3.309976 |

All runs scored 8,998 of 9,216 input positions during the measured steps. Both prototype runs wrote the same `losses.txt` bytes and final model hash. This is a combined timing comparison on a local fixture. The prototype and reference use differently batched floating-point operations and produce slightly different values. SDPA selected the math backend on this Windows installation for the measured GQA shape. The run gives no evidence about FlashAttention speed, quality at the official budget, or cluster throughput.

The G5 pytest suite passed 117 tests. The patch updates two existing Muon assertions to match the arm's positive provisional rates and separately tests rejection of a missing Muon rate.

The prototype preserves the reference parameter layout and idle-expert update semantics. Its sparse GEMMs use a common padded capacity and still read that capacity once per dispatch. Idle-expert tracking still transfers a compact activity mask once per step. Expert parallelism, sharded optimizer state, and vocabulary-parallel cross-entropy would be subsequent distributed work.
