# Udit — G5 Architecture

Complete audited reference suite plus the tested ~100M Kaggle DDP pilot and the XAI/checkpoint/1,000-step add-on.

## Latest configuration

**`configs/config_v0.yaml` is the canonical latest base YAML.** It retains the official open production sizes pending TSAI/G4 input. Every setting has a source comment. Do not replace the production placeholders with experimental pilot sizes.

The runnable config is base YAML merged with a selected override:

- `configs/tiny_moe.yaml`: official small reproducibility/reference checks.
- `configs/kaggle_100m.yaml`: 99,122,560-parameter model, two-GPU DDP, 200 updates, 64-document slice.
- `configs/kaggle_100m_full_data.yaml`: same 200-update model with full-corpus ingestion.
- `extensions/xai_1000/configs/xai_1000_full_data.yaml`: latest 1,000-step experiment with full-corpus ingestion, native XAI, Logit Lens and random Top-K SAE probe. This is an override, not a second production base.

No parameter keys were renamed or removed for Kaggle. The checker adds the `kaggle_100m_pilot` profile value. Actual model parameters, merged config and provenance are recorded in each run's manifest.json.

## Code

- `harness/train.py`: original single-process reference.
- `harness/train_ddp.py`, `harness/ddp_utils.py`: replicated DDP with exact global token budgets, distinct rank window shards, gradient reduction and rank-specific resume state.
- `harness/model.py`, `harness/optimizers.py`, `harness/input_utils.py`: model, optimizers and document-aware data ingestion/curriculum.
- `harness/check_config.py`, `schema_fields.json`, `pending_size_fields.json`, `source_audit.py`: structure/source/invariant checks and explicit pending production fields.
- `harness/metrics_contract_g8.md`: metrics contract and DDP extensions.
- `extensions/xai_1000/audit_ddp.py`: metrics, checkpoint-state and run-comparison checks.
- `experiments/plan_v0.md`: planned architecture studies.
- `tests/`: reference/config/model and new two-process DDP tests.
- `assets/tokenizer.json`: pinned BrahmicTokenizer-131K artifact; Kronecker source/license is vendored under harness/vendor.

## Run from this directory

```bash
python harness/check_config.py --override configs/kaggle_100m.yaml
python -m torch.distributed.run --standalone --nproc_per_node=2 \
  harness/train_ddp.py --device cuda --seed 1234 \
  --data-path /path/train.jsonl --validation-data-path /path/validation.jsonl \
  --out /path/new_run --stop-after 5
```

For Kaggle use `KAGGLE_100M_DDP.ipynb` and README_KAGGLE.md. For the latest XAI/1,000-step experiment use `extensions/xai_1000/KAGGLE_XAI_CHECKPOINT_1000.ipynb`; attach the same original code-bundle and real-data datasets. Its configs/helpers are written outside the immutable training tree so previous checkpoint code hashes stay stable. The external override can also be passed directly to train_ddp.py with `--override`.

## Evidence and limits

`evidence/` records local checks: 0 config errors, 23 config regressions, two-process CPU/Gloo repeat/resume checks, actual-size CUDA forward/backward and bounded real-data inspection. `extensions/xai_1000/local_xai_verification.json` records full-model local CUDA XAI gradient/RNG isolation. Historical reference notes remain in README_REFERENCE.md and AUDIT_REFERENCE.md. Kaggle 200-step results supplied by the user passed stability, rank equality and five-step repeat checks; these local evidence files are not a replacement for retaining those separate run artifacts.

The source remains FP32 with correctness-oriented attention and dense all-expert MoE execution. DDP is implemented; ZeRO/EP/TP/CP remain contracts. G4 KE2 is pending; the current embedding is the Kronecker reference. The SAE reference is untrained. Training data, model weights and optimizer checkpoints are not included in this code folder. Retain the original config/code/data/software/world size when resuming a checkpoint.
