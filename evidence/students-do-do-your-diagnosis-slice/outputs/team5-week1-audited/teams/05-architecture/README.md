# G5 Week 1 audited experimental handoff

This separate suite preserves the original submission and all previous experimental evidence. Start with AUDIT.md, then configs/config_v0.yaml and configs/tiny_moe.yaml. Source comments distinguish instructor statements, pending G4 information and G5 experimental defaults. The richer design/research documents in other output folders remain proposals, not automatically implemented switches.

## Tuesday handoffs

- G7: `configs/config_v0.yaml`, tiny override, checker plus its `source_audit.py` and `schema_fields.json` dependencies. Production dimensions remain visibly open.
- G6: whole harness/vendor directory, tiny override, requirements, tests and recorded run evidence. Reference is single-process FP32, standard residual, Kronecker v1. Dense expert evaluation is correctness-oriented, not a performance kernel. Use real 131072 vocabulary, not GPT-2.
- G8: `harness/metrics_contract_g8.md` and sample `metrics.jsonl`; logger arrives 29 Oct. No private roster included.
- TSAI: `experiments/plan_v0.md`; approval remains pending.

## Bash verification (Linux / Kaggle / WSL with its own PyTorch install)

Run from the directory containing `teams/05-architecture`, which in this package is `outputs/team5-week1-audited`. Supply the **actual pinned Brahmic tokenizer.json**; it is not copied into the archive.

```bash
set -euo pipefail
G5=teams/05-architecture
TOKENIZER=/absolute/path/to/BrahmicTokenizer-131K/tokenizer.json
DEVICE=cuda  # change to cpu if no CUDA; compare two runs on the same device
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=1234
python -m pip install PyYAML numpy tokenizers
# Install a suitable torch build for your environment separately; preserve a working CUDA install.
python "$G5/harness/check_config.py" "$G5/configs/config_v0.yaml" \
  --override "$G5/configs/tiny_moe.yaml"
python -m unittest discover -s "$G5/tests" -v
python "$G5/harness/train.py" --config "$G5/configs/config_v0.yaml" \
  --override "$G5/configs/tiny_moe.yaml" --seed 1234 --device "$DEVICE" \
  --tokenizer "$TOKENIZER" --out run1
python "$G5/harness/train.py" --config "$G5/configs/config_v0.yaml" \
  --override "$G5/configs/tiny_moe.yaml" --seed 1234 --device "$DEVICE" \
  --tokenizer "$TOKENIZER" --out run2
cp run1/loss.txt run1.log
cp run2/loss.txt run2.log
diff -u run1.log run2.log
python "$G5/harness/verify_runs.py" run1 run2
```

`diff` prints nothing and exits 0 when exact. `run1.log` and `run2.log` above are deliberately copies of the numeric loss trace. Console summaries and `metrics.jsonl` contain wall time/throughput and must not be diffed byte-for-byte. New output directories are required; the runner refuses overwrite.

After TSAI supplies sizes and G4 is integrated, fill every production null, update sources and production KE status, then:

```bash
python "$G5/harness/check_config.py" "$G5/configs/config_v0.yaml"
```

That final no-overlay command is expected to fail **today**, not show fabricated zero errors. It must pass after genuine resolution. A checker pass is structural/contract validation, not proof a large model fits GPU memory. The tiny reference gate can use the explicitly sourced overlay.

## Windows local runtime used for evidence

Python: `C:\Users\udisi\Documents\Codex\2026-08-01\now\outputs\Assignment_6\.trainenv\Scripts\python.exe`; tokenizer: `D:\github_repos\BrahmicTokenizer-131K\tokenizer.json`. This path is machine-specific, not embedded as a portable default. The Bash commands above are for Bash, not PowerShell.

## Important limits

- Repeated Code/Hindi fixture checks determinism and learning mechanics; it is not the 31.66M-token mixed-data training experiment or a quality benchmark. JSONL mode supports separate complete short documents with exact-byte accounting; it rejects over-context documents until proper long-document accounting is implemented.
- Tiny sizes and Muon/AdamW rates are G5 hypotheses. Full-scale sizes stay open until 31 Oct.
- Local gate does not certify Kaggle, DDP, DeepSpeed or another GPU/software version. Repeat there using identical environment per pair.
- Telemetry, logit lens and failure-injection checks have their own tests. G8 temporal alarms and G6 timing/FP64 gates remain their integrations.
- To submit later, copy this exact team directory into the lab checkout, review the diff, branch/add/commit/push and create PR for Shivanshu. This task has not pushed or opened a PR.
