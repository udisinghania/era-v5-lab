# Kaggle upload and two-GPU verification

Prepared 25 October 2026. No remote upload or training has been performed.

## Upload only these prepared files

1. Upload team5_kaggle_bundle.zip (133.4 MiB) as a PRIVATE Kaggle dataset. It includes harness code/configs/tests, Brahmic tokenizer, official Kronecker source/licence, pilot raw records/token arrays and manifests. Do not upload your entire Codex folder, virtual environment or previous run directories.
2. Import Team5_Kaggle_Verification.ipynb into a Kaggle notebook. This is the notebook, not an additional data file.

Both files are in this local folder. Example dataset name: team5-moe-pilot-v0. Preserve all data files, particularly .jsonl.gz and .bin, without conversion. The combined corpus contains Samanantar-derived CC-BY-NC-4.0 data and other source licences; keep the dataset private and preserve provenance.

## Kaggle steps

1. Sign in at https://www.kaggle.com/datasets and create a new private dataset using the ZIP. Kaggle may expand the ZIP; the notebook handles either expanded files or the original archive.
2. Create a notebook at https://www.kaggle.com/code and import the supplied .ipynb.
3. Use Add Input to attach your new private dataset.
4. When ready to execute, choose GPU T4 x2 in notebook accelerator settings. Enable Internet only if missing dependencies need installation.
5. Run the setup cells in order: discover/copy files; inspect both GPUs; validate data/tokenizer; run correctness tests. These cells do not perform optimizer updates.
6. For the first distributed check, edit the training cell: RUN_TRAINING=True, CONFIG='configs/verification_v0.yaml', BACKEND='ddp', PROCESSES=2, RUN_NAME='tiny_ddp_a'. Run that cell.
7. Change only RUN_NAME to tiny_ddp_b and run the training cell again. Run the comparison cell with RUN_A='tiny_ddp_a' and RUN_B='tiny_ddp_b'. Expect byte-identical loss/validation traces if repeatability passes; do not claim success before the comparator passes.
8. For 100M: use CONFIG='configs/verification_100m.yaml', names model100m_ddp_a then model100m_ddp_b, same backend/processes. Both are 20-step runs. Change comparison names to that pair and run it.
9. Run the final results cell and download team5_results.zip before ending the session. It includes completed-run manifests, traces, metrics and any saved comparison outputs, plus correctness results. It does not contain a trained-weight checkpoint: save/restore integration is not yet implemented.
10. Set RUN_TRAINING=False after finished to avoid unintended reruns when executing the whole notebook again. Output names cannot be reused.

## Locations

- Attached uploads: under /kaggle/input/ (actual dataset path is discovered automatically).
- Writable harness: /kaggle/working/team5_bundle/harness
- TOKENIZER: assets/tokenizer.json inside the harness folder.
- DATA_DIR: printed by setup; either original input data folder or extracted working/data.
- Run output: /kaggle/working/team5_runs/<RUN_NAME>
- Download artifact: /kaggle/working/team5_results.zip

## Direct notebook command, after setup

The prepared notebook variables DATA_DIR and TOKENIZER eliminate guessed input paths. An IPython code cell can also run:

```python
!python -m torch.distributed.run --standalone --nproc_per_node=2 run.py --train --device cuda --backend ddp --config configs/verification_100m.yaml --data-dir "{DATA_DIR}" --tokenizer "{TOKENIZER}" --out /kaggle/working/team5_runs/model100m_ddp_a
```

For the second run, change only the output suffix to model100m_ddp_b, then:

```python
!python compare_runs.py /kaggle/working/team5_runs/model100m_ddp_a /kaggle/working/team5_runs/model100m_ddp_b
```

Use either the notebook training helper or these direct commands for a given output name, not both. Commands start training; the helper prints the command without running while RUN_TRAINING=False.

## Limits

Two T4s test two-GPU DDP; they do not verify four GPUs. Ordinary DDP replicates model states. The 100M model's memory and performance on T4 x2 remain unmeasured. ZeRO-3 is a separate experimental integration check after DDP succeeds; it is not automatically installed or run. Compare single-GPU versus DDP numerically only with matching config/data/precision and preferably the same Kaggle session. Laptop and Kaggle outputs are different hardware/software environments.
