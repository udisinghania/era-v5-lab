# G5 audited Week 1 suite v2

This separate revision implements the 26 Oct refinement. Original `team5-week1-audited` and older research runs remain unchanged. No new external dependencies: no transformer_lens / sae_lens. Keep the entire harness directory, vendor license/provenance, schema and source auditor together.

## What runs and what remains a contract

Runs: FP32 single-process Kronecker/SwiGLU/GQA tiny MoE; exact CE/PPL/BPB; raw/token-shard loader; isolated shuffled sampling; three-stage seq/theta/aux schedule; native detached XAI/SAE-ready hooks and optional Top-K probes. No domain labels are required by the config, schema or checker.

Contract only: ZeRO-3, expert/data-parallel topology and bucket sizing. The checker enforces FP32 routing at stage 3; train.py refuses stage 3 or multiprocess invocation until a real engine is implemented and verified. It does not secretly execute stage 0. Current `expert_data_parallel` spelling is a G5 architecture contract, not a claim that every framework uses that option name.

Still external: G4 KE2 delivery/adapter, G8 logger/temporal alarms, production size injection and TSAI approval. All production size nulls remain genuine checker errors; tiny overrides resolve them for reference verification. Stage-0 concrete bucket numbers are inactive reference values, not tuned cluster defaults.

## Verification commands (Bash)

Run from the directory containing `teams/`. Use the pinned tokenizer and an existing suitable PyTorch install. Outputs must be new directories.

```bash
set -euo pipefail
G5=teams/05-architecture
TOKENIZER=/absolute/path/to/BrahmicTokenizer-131K/tokenizer.json
export BRAHMIC_TOKENIZER="$TOKENIZER"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=1234
python "$G5/harness/check_config.py" --override "$G5/configs/tiny_moe.yaml"
python -m unittest discover -s "$G5/tests" -v
for RUN in run1 run2; do
  python "$G5/harness/train.py" --seed 1234 --device cuda \
    --tokenizer "$TOKENIZER" --out "$RUN"
done
cp run1/loss.txt run1.log
cp run2/loss.txt run2.log
diff -u run1.log run2.log
python "$G5/harness/verify_runs.py" run1 run2
```

`--device cpu` is also supported; compare repeats on the same hardware/software. We do not promise CPU=CUDA or cross-version bitwise identity. Only numeric `loss.txt` traces should have empty diff; wall times differ. Fixture is a repeated two-document wiring test; no capability claim. Every-step decrease is tested for that fixture only, not promised for arbitrarily changing real batches or changing context/theta.

## Your local dataset

`--data-path` overrides `data.dataset_path`. Default `fixture` needs no dataset. Default `data.mode=deterministic_slice` uses the first `slice_documents` documents in sorted shard order, followed by an isolated seeded random sampler. `--slice-documents N` changes this bound. A sourced override with `data.mode: "full"` loads all documents; this does not automatically change the model to 100M. Model dimensions remain independent of corpus size.

Supported paths:

- `.jsonl`: one object with string `text` per line; `.jsonl.gz` also supported.
- `.txt`: each line, including its newline bytes, is a document. Blank newline-only lines still represent text bytes. No silent newline normalization.
- `.bin`: little-endian uint32 stream; BOS/EOS delimit documents. Required sidecar `<filename>.meta.json`: `{"dtype":"uint32","tokenizer_sha256":"<actual tokenizer SHA256>"}`. Do not assert a pin unless the data was actually produced with that tokenizer.
- `.pt`: safe `torch.load(weights_only=True)` integer 1D stream or 2D document rows in `input_ids`, with `tokenizer_sha256` in the dictionary or sidecar. Trailing PAD is stripped from 2D rows; no float token tensors or arbitrary pickle objects.
- Directory: sorted recursive supported shards; binary shards take precedence over raw text copies to avoid training twice on the same corpus. Use an explicit file or curated shard directory to select data precisely. Do not point to a folder containing both training and validation shards; pass those paths separately.

Canonical `.pt` example: `torch.save({'input_ids': integer_tensor, 'tokenizer_sha256': actual_sha}, 'train.pt')`.

Long documents become fixed-size windows without crossing document boundaries. The preceding token is carried as chunk context, all content targets are scored once, and BPB uses exact scored token bytes. Special role/control tokens with no original text-byte interpretation are rejected. Pretokenized documents must reconstruct valid UTF-8 with the pinned tokenizer. Raw text is additionally checked byte-for-byte against that reconstruction.

Example:

```bash
python "$G5/harness/train.py" --seed 1234 --device cuda \
  --tokenizer "$TOKENIZER" --data-path /data/train.jsonl \
  --validation-data-path /data/validation.jsonl \
  --slice-documents 64 --out real_slice_run1
```

Without explicit validation, a deterministic document-hash partition keeps identical documents on one side; requires at least two distinct documents. With explicit validation, exact document overlap fails. This is an exact-duplicate check, not semantic decontamination. Evaluation/probe uses at most 64 fixed windows; it is a sampled diagnostic, not a full-corpus quality score. Shard hashing/delimiter scanning may inspect a full file even in slice mode; text reconstruction and cache writing stop at the selected document limit.

Prepare a new pinned binary shard without training:

```bash
python "$G5/harness/prepare_tokens.py" --input /data/train.jsonl \
  --tokenizer "$TOKENIZER" --out /data/prepared/train.bin
```

Windows current corpus example: `--data-path "C:/Users/udisi/Documents/Codex/2026-10-24/students-do-do-your-diagnosis-slice/outputs/team5-pilot-data-v0/train.jsonl.gz"` with its separate `validation.jsonl.gz`. Existing uint32 files need a trustworthy tokenizer sidecar or preparation from verified raw text. No original corpus file is modified by this suite.

## Curriculum and hook API

Tiny stages keep seq_len=64 and theta=1e6 constant to isolate the empty-diff gate; aux decays 0.01 -> 0.005 -> 0.001 over 10%/70%/20%. Base production stages leave lengths open and propose theta 1e4 -> 1e5 -> 1e6. Training length/theta are applied at stage boundaries; evaluation uses a fixed maximum length and final theta for comparability. Fractions/monotonicity are validated even when curriculum is disabled. Sampler resets deterministically at each stage as chunk geometry changes.

`model.hooks.register(callback)` provides detached owned copies at resid_mid, mlp_out, moe_router_logits. Callbacks cannot change model tensors; snapshots are bounded to one forward and contain only valid positions. Register a per-point/layer custom SAE with `register_sae_probe`. Optional built-in probe is disabled by default. The random Top-K reference is not a trained SAE; trained mode needs an explicit compatible encoder/decoder checkpoint and has its SHA recorded. See metrics_contract_g8.md for formulas, labels, observation-window alarms and KL direction. No module objects are loaded from untrusted pickle.

## Tuesday handover

G7: base/tiny YAML and checker dependencies plus explicit open fields. G6: complete harness, loader/shard contract, tests and stage-0 evidence; actual ZeRO-3/EP engine remains work to implement. G8: exact loss/eval/explain/curriculum dictionary and sample JSONL. TSAI: revised quantitative plan; approval pending. Before Saturday, fill real production values/sources, integrate delivered contracts and run checker without tiny override, then regenerate evidence after source changes. Nothing has been pushed or submitted automatically.
