# Separate architecture sandbox

Start with REPORT.md for measured results, PLAN.md for predeclared bars, and RESEARCH_AS_OF_2026-10-25.md for source links and deferred features. This directory is separate from `outputs/team5-config-v0-submission`.

## Files

- `configs/config.json`: runnable tiny latent/reversible experiment. Every setting is `{ "default": ..., "source": { "ids": [...], "reason": ... } }`. `_sources` resolves each identifier to instructor/user evidence, exact PDF fingerprint/pages, paper, artifact or Team 5 hypothesis.
- `configs/control_standard_moe.json`: full-width expert control.
- `configs/control_stored_activations.json`: same latent architecture with ordinary backprop through reversible equations.
- `configs/optional_100m_kaggle.json`: separate ~100M-total proposal, NOT trained. No claim of compatibility with original checkpoints.
- `harness/check_config.py`: audits required values, source presence/IDs, supported options and key dimension relationships; rejects unknown fields. Cannot establish whether a cited source supports a choice or whether TSAI approves it.
- `harness/model.py`: explicit small research implementations.
- `harness/train.py`: opt-in training, valid-target normalization, deterministic reference kernels, manifests, diagnostics, checkpoint and final tensor fingerprint.
- `tests/test_sandbox.py`: correctness checks, including reversible gradients and a broken inverse sentinel.
- `runs/`: independent results. `failed_logging_integration_attempt` is an incomplete initial attempt, NOT evidence of a passed run.

## Check and inspect (no training)

From this sandbox directory, with Python containing PyTorch, numpy and tokenizers:

```text
python harness/check_config.py configs/config.json
python harness/train.py --config configs/config.json
```

Inspect the actual runtime config in a run's manifest. A source records provenance or a hypothesis, not scientific proof.

## Repeat the tiny pair later

Use the SAME Python/environment and fresh output directories:

```text
python harness/train.py --train --device cuda --config configs/config.json --data-dir DATA_DIRECTORY --tokenizer TOKENIZER_JSON --out runs/new_latent_a
python harness/train.py --train --device cuda --config configs/config.json --data-dir DATA_DIRECTORY --tokenizer TOKENIZER_JSON --out runs/new_latent_b
python harness/compare_runs.py runs/new_latent_a runs/new_latent_b
```

`model_final.pt` is a trusted LOCAL checkpoint containing model state and resolved config. The model class is custom; it is not a Hugging Face AutoModel checkpoint. There is no resumable-optimizer/checkpoint guarantee in this sandbox.

## Kaggle later

Do not overwrite the original Kaggle bundle. Upload this code as a separate private code dataset and attach the existing private data/tokenizer bundle. Copy code to `/kaggle/working`, keep data read-only, and pin the actual tokenizer JSON path. Source PDF files need not be uploaded; their recorded hashes/pages are provenance, not runtime dependencies. Do not replace Kaggle's installed PyTorch automatically.

Before 100M, run a two-GPU TINY check of THIS new custom backward:

```text
python -m torch.distributed.run --standalone --nproc_per_node=2 harness/train.py --train --device cuda --backend ddp --config configs/config.json --data-dir DATA_DIRECTORY --tokenizer TOKENIZER_JSON --out runs/kaggle_tiny_ddp_a
```

Run again to a fresh `_b` directory and compare. Only after that passes should the optional larger config be used in the same command. The larger config remains FP32 for an understandable control; FP16 reconstruction needs a separate correctness check. DDP replicates weights/state, it does not pool the two GPUs' memory. Performance/memory on T4 x2 has not been measured for this architecture.

## Scope and limitations

Short windows and only two blocks do not establish long-context performance. The full-vocabulary dense output head remains large despite Kronecker inputs. FP32 reconstruction has roundoff; near a routing tie, deeper reconstruction could change expert selection. Existing tests cover the recorded small cases, not arbitrary depth, precision or hardware. No expert parallelism, production fused kernels, Mamba/GDN/MLA/DSA, MTP, Muon, or low-bit training is implemented.

Training metrics include diagnostics/snapshots and are descriptive, not kernel microbenchmarks. See measured scope in REPORT.md. Inputs retain source restrictions; this package does not redistribute the corpus/tokenizer. Instructor-required YAML submission is unchanged.
