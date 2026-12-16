> Scope correction, 25 October 2026: This is a historical engineering prototype, NOT the instructor-aligned 27 October submission. Its colleague/V4-referenced defaults must not be adopted as V5 architecture decisions. Use the separate team5-config-v0-submission candidate, keep sizes open until TSAI supplies them on 31 October, and hand config/checker to Team 7.

# Team 5 Kronecker/Brahmic MoE harness

Updated 25 October 2026: the user completed two 500-step tiny single-GPU runs. Training and validation loss traces are byte-identical; see TRAINING_REVIEW.md. The runner requires an explicit `--train` flag. Correctness tests themselves never call an optimizer update.

## What is built

| Configuration | Architecture | TOTAL trainable parameters |
|---|---|---:|
| configs/config_v0.yaml | 2 layers, width 128, 4 experts, top-1, per-expert SwiGLU width 256, context 128 | 18,744,960 |
| configs/config_100m.yaml | 10 layers, width 384, 4 experts, top-1, per-expert SwiGLU width 896, context 512 | 100,686,720 |

Both use Kronecker-only input representations, BrahmicTokenizer-131K, RoPE and RMSNorm, no dropout, no capacity-based token dropping, and an untied linear output classifier. The large vocabulary makes the tiny version larger than its layer dimensions might suggest: its output classifier alone has 16.78M parameters. The input projection is 1.05M. The output classifier is not a conventional input embedding. Neither configuration is a pretrained model.

Every YAML setting has `default` and `source`. The colleague-reported V4 optimizer settings are preserved as reported references: AdamW betas 0.9/0.95, epsilon 1e-10, weight decay 0, clipping 1.0, constant LR 1e-4. A peak LR does not establish a complete warmup/decay recipe, so this short pilot explicitly uses constant LR. These settings have not been tuned for this architecture. Router balance coefficient 0.01 is our separate provisional choice.

## Data and byte correctness

Use the separate team5-pilot-data-v0 candidate: 31.66M content training tokens across English, Python, math and 11 Indic languages, with a separate held-out split. It contains noncommercial Samanantar-derived material; its provenance and release limitations remain applicable. No XNLI test data is used or downloaded. Colleague-reported XNLI experiments can establish engineering behaviour but do not establish general model capability or an uncontaminated XNLI evaluation.

The input adapter constructs exact bytes by reversing the tokenizer's ByteLevel alphabet, including partial UTF-8 tokens. It does not use decode([id]).encode(), which changes bytes for 1,306 normal tokens in this artifact. Byte-length overflow fails rather than silently truncating tokens. Kronecker byte buffers are reconstructed from the pinned tokenizer and are not persistent checkpoint state. The tokenizer artifact is included in assets/ with its original bytes.

The data loader creates windows INSIDE each document, shifts next-token labels and ignores padded targets. A boundary token is appended per document in the prepared data. It never teaches a prediction from one document into an unrelated next document. Within a long document, each continuation window shares one boundary token with its predecessor so next-token targets are covered. The first validation windows are a fixed engineering subset; they are NOT a representative full-domain quality evaluation.

## Safe inspection — no training

Run commands from this package folder. An available local interpreter is:

```powershell
$pythonExe = 'C:\Users\udisi\Documents\Codex\2026-08-01\now\outputs\Assignment_6\.trainenv\Scripts\python.exe'
& $pythonExe run.py --config configs/config_v0.yaml
& $pythonExe run.py --config configs/config_100m.yaml
& $pythonExe run.py --config configs/config_v0.yaml --check-inputs --data-dir ../team5-pilot-data-v0 --tokenizer assets/tokenizer.json
& $pythonExe tests/test_correctness.py --tokenizer assets/tokenizer.json
```

Inspection only counts parameters analytically; it does not allocate the 100M model. Input checks verify the tokenizer fingerprint and the dataset file hashes. Tests are correctness-only. Do not install into or alter the old environment automatically; it is reused read-only.

## Training commands — prepared, NOT executed

Single CPU or GPU, respectively:

```text
python run.py --train --device cpu --backend plain --config configs/config_v0.yaml --data-dir ../team5-pilot-data-v0 --tokenizer assets/tokenizer.json --out runs/cpu_a
python run.py --train --device cuda --backend plain --config configs/config_v0.yaml --data-dir ../team5-pilot-data-v0 --tokenizer assets/tokenizer.json --out runs/gpu_a
```

For a same-setup repeat, run again with a fresh directory (e.g. gpu_b), then:

```text
python compare_runs.py runs/gpu_a runs/gpu_b
```

The comparison requires completed runs, compatible recorded configurations/environments, and byte-identical loss and validation trace files. Throughput/timing records are deliberately separate and are not expected to match byte-for-byte. Two completed tiny single-GPU runs now provide byte-identical trace evidence; see TRAINING_REVIEW.md.

For Kaggle dual GPUs, use Linux and torchrun:

```text
torchrun --standalone --nproc_per_node=2 run.py --train --device cuda --backend ddp --config configs/config_v0.yaml --data-dir /kaggle/input/YOUR_DATASET_PATH --tokenizer assets/tokenizer.json --out /kaggle/working/runs/ddp_a
```

On an actual four-GPU node, change process count to 4. Two T4s do not emulate a four-GPU run. The effective global batch stays 8: world size 1 accumulates 8 microbatches, world size 2 accumulates 4, and world size 4 accumulates 2. Valid target counts, not padded sequence lengths, normalize gradients. Epoch permutations and global sample positions are shared across configurations. DDP does not shard model state.

For experimental DeepSpeed ZeRO-3, install a compatible DeepSpeed build on Linux/CUDA and use the same torchrun command with `--backend deepspeed`. ZeRO stage 3 settings are constructed from the effective batch and precision settings inside run.py. This branch is implemented but NOT exercised locally. It must pass its own integration tests before a support claim. Checkpoint save/resume and health alarms remain integration work with Teams 7/8.

Initial precision is FP32 for the reference. To investigate T4 memory/performance later, create a separately sourced config with precision=fp16 and validate loss scaling and stability. The runner uses GradScaler for plain/DDP AMP. It forces math attention for the reference; optimized kernels must be a separate tested arm. Exact equality across CPU/GPU, world sizes or frameworks is not promised. Cross-setup comparison is an optional numerical test:

```text
python compare_runs.py runs/gpu_a runs/ddp_a --cross-setup --atol 1e-5
```

The 1e-5 value is a proposed diagnostic threshold, not an observed result or a universal reproducibility guarantee.

## Metrics and monitoring boundary

- step: completed optimizer updates.
- loss_ntp: global valid-token-weighted next-token cross-entropy, natural-log units per token, BEFORE that update.
- router_aux_loss: token-weighted mean of per-microbatch router balancing losses; not the same as a whole-global-batch router objective.
- loss: loss_ntp + router_aux_coefficient * router_aux_loss.
- tokens_per_second: aggregate valid training targets / slowest rank's elapsed optimizer-step time. Includes transfers and reductions; excludes setup, validation and checkpoint writes. Synchronizes CUDA.
- router_counts: valid-token assignments by layer/expert, globally summed.
- peak_memory_allocated_bytes: rank-0 allocator peak when CUDA is used; not global memory or max across ranks.
- val_loss_ntp: token-weighted NTP loss over the fixed held-out subset; auxiliary loss excluded.

Local writers flush every 10 optimizer steps and on normal close. Team 8's actual writer and alarms are not integrated. Timing differs between steps; loss_trace.jsonl contains only deterministic-target fields. Evaluation has its own validation_trace.jsonl. Manifests record source/config/data/tokenizer identities, environment and batch semantics. An existing output directory is rejected.

## Completed verification

See correctness_results.json and tests/test_correctness.py:
1. All normal token byte mappings audited, including 1,306 lossy-decode cases.
2. Global sample order consistent for simulated world sizes 1/2/4.
3. Document windows and padding do not cross records.
4. Causal attention unaffected by future inputs.
5. Sparse expert output and gradients match a slow reference; a deliberately wrong output is rejected.
6. Kronecker outputs and projection gradients match the reference codec.
7. Tiny model parameter count and repeated CPU forward results match.
8. CUDA forward/backward is finite and repeated forward loss matches, with NO optimizer update.

Completed: two 500-step single-GPU tiny runs, byte-identical same-setup training/validation traces, decreasing losses and logged throughput/memory. Still NOT RUN: CPU training repeat, cross-device/framework comparisons, 2/4-GPU DDP, DeepSpeed ZeRO-3, complete validation and standardized performance benchmarks. The 100M configuration was analytically inspected; it was not instantiated or fitted to GPU memory.

## Files and provenance

run.py is the launcher/training loop, model.py defines the decoder/MoE, data.py handles bounded windows, common.py validates sourced configs and byte mappings, and compare_runs.py compares completed runs. The official Kronecker implementation is snapshotted under vendor/kronecker_embeddings with its Apache licence at vendor/KRONECKER_LICENSE; original repository files were not changed. Byte buffer construction is provided separately in common.py. See vendor/provenance.json for source file hashes.

Use experiments/plan_v0.md for pending arms and Oct 27 handoffs. Earlier standard-embedding and 988M drafts are historical proposals, not this package's implemented architecture. In the lab repository the lead still chooses topic folders under teams/05-architecture/; no PR has been opened.

## Kaggle JSONL transport fix — 25 October 2026

Kaggle may decompress .jsonl.gz uploads into .jsonl. The input verifier now checks independently computed plaintext hashes when compressed files are absent, and the loader supports both representations. Binary token hashes remain mandatory. This changes source fingerprints: use fresh run pairs on the corrected code. Gzip/plain loading and corrupted-file rejection passed local checks.
