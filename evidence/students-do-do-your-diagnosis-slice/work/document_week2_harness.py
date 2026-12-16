from pathlib import Path
T=Path('outputs/g5-week2-harness/teams/05-architecture')
(T/'harness/requirements-week2.txt').write_text('''# Keep the existing working CUDA build; do not replace it just to run this harness.
torch>=2.5
numpy>=1.24
PyYAML>=6.0
tokenizers>=0.20
''',encoding='utf8')
(T/'docs/HARNESS_WEEK2.md').write_text('''# G5 Week-2 harness — review and run guide

## Scope

- Based on lead checkout 5730f972c614619206359937c9befbacb3cb4af6 (1 Nov).
- New G5-owned implementation. Accepted train.py, check_config.py, config_v0.yaml,
  configs/arms and plan_v1.md are unchanged.
- No dependency on G6 model/defaults. The --arm adapter translates the lead's
  explicit LR/optimizer/expert overrides, not G6's inherited implementation choices.
- Core: raw-byte KE input, eager GQA, full-head RoPE, RMSNorm, SwiGLU routed/shared
  experts, actual selected-token dispatch, FP32 router/loss, heldout NLL/BPB/PPL.
- Single process/device only. No DDP/ZeRO, reversibility, compilation, local-window
  attention or built-in Muon claimed. Unsupported selections fail; they are not ignored.
- EXP-2 optimizer and attention-owner mechanisms require later integration. EXP-5
  head semantics require G4 agreement. Native optional MTP is the same kind of
  separate t+2 linear head as Week 1, not a stacked MTP architecture.

## File map

| File | Purpose |
|---|---|
| harness/train_week2.py | Train, evaluate, log, checkpoint/resume and record provenance |
| harness/check_week2.py | Runtime preflight; separate from the accepted Week-1 checker |
| harness/week2/artifacts.py | Strict v0 identity, G4 format/hash and all-token byte checks |
| harness/week2/data.py | JSONL/TXT, deterministic sampling, document-isolated windows |
| harness/week2/model.py | Native reference backbone, sparse experts and two head implementations |
| harness/week2/evaluation.py | Next-token NLL sums, exact byte denominator, PPL/BPB |
| harness/week2/config.py | Explicit G5 schema, safe resolution and lead-arm translation |
| configs/week2/t1.yaml, t2.yaml, t3.yaml | Exact prescribed dimensions and lead budgets |
| configs/week2/smoke_resolution.yaml | Explicit provisional choices for tests only |
| tests/test_week2*.py | Mathematical, gradient, data, configuration and artifact tests |
| results/harness_week2 | Executed evidence; read status/limitations before citing |

## Fixed sizes and budgets

| Profile | Width/layers | Q/KV heads | Routed/shared | Expert width | Context | Batch/steps |
|---|---|---|---|---|---|---|
| T1 | 256/6 | 4/2 | 8/1 | 512 | 1024 | 8/245 |
| T2 | 512/8 | 8/2 | 16/1 | 768 | 2048 | 8/1221 |
| T3 | 640/10 | 10/2 | 16/1 | 896 | 2048 | 8/1221 |

All have 131072 vocabulary and top-2. Seeds per lead: 1234/1235/1236.
LR arms: 1e-4, 3e-4, 1e-3, 3e-3, 1e-2. No earlier draft sweep/budgets are used.
Expert FFN is model.moe.ffn_hidden, each gated branch has that width.
AdamW: betas .9/.999, epsilon 1e-8, decay 0, constant LR, clip 1, as plan/default
recipe; no V4 values imported. Stage choices and head decisions are not inferred.

## Pending decisions and run gating

Profiles keep rope_theta, norm_eps, expert bias, tying/head mode, MTP/weight and
reversibility pending. All are concrete only in the explicitly unapproved smoke
resolution. Reversibility must currently be false; other values are rejected.
Only bias-free experts, full-head RoPE and no dynamic router bias are implemented.
Changing supported algorithms later requires correctness evidence, not just YAML.

A result-bearing run requires:
- an actual agreed resolution (approval.status=agreed and a real approval reference);
- evaluation.approved=true after the data/scoring policy is agreed;
- GPU BF16 (native capability >=8; no silent T4 FP16 substitution);
- data-owner full-fingerprint zero-match provenance bound to this holdout;
- a resolved positive LR, supported optimizer, unchanged profile/budget.

Do not mark agreements as approved merely to bypass a check. --smoke marks results
as ineligible; this is the intended development path while interfaces are pending.
--stop-after yields an incomplete result; a time cap prevents eligibility. G8
integration is separately recorded and is not faked by the native JSONL writer.

## Setup and artifact preparation

Use a working PyTorch/CUDA environment. Install remaining dependencies from
harness/requirements-week2.txt without replacing the working CUDA build.
Run below from repo root after applying this overlay:

```bash
python -m pip install -r teams/05-architecture/harness/requirements-week2.txt
# Supply the baseline tokenizer locally. G3's builder verifies its expected hash.
G5_CACHE=/absolute/path/to/g5-cache
mkdir -p "$G5_CACHE/tables"
python teams/03-tokenizer/v0/build_v0.py /absolute/path/to/baseline/tokenizer.json "$G5_CACHE/tokenizer_v0.json"
python teams/04-ke2/src/build_tables.py --tokenizer "$G5_CACHE/tokenizer_v0.json" --out "$G5_CACHE/tables" --pos-dims 32
```

No automatic tokenizer download. v0 SHA256 is
2de039f20d17afd17615095c406c43087359673b767ed0fe2c480b995f2af8e5.
The baseline and v0.1 are different artifacts and are rejected. G4's checked-in
baseline table is not relabelled as v0: use the provider builder and record its
output identity. Confirm the rebuild with G4. No large tokenizer/table/corpus or
checkpoint belongs in this PR.

G4 format v2 NPZ stores kind=raw, bytes uint8[V,P], lengths int16[V], tokenizer
hash and content hash. Loader checks these and independently validates EVERY row
against inverted ByteLevel token strings / literal added-token bytes. It also
requires every scored text's token bytes concatenate to exactly its UTF-8 bytes.
No per-token Unicode decode fallback and no silent truncation are allowed.

## Preflight

```bash
# Deliberately fails with pending-baseline diagnostics, not a crash.
python teams/05-architecture/harness/check_week2.py teams/05-architecture/configs/week2/t1.yaml
# Valid smoke specification and artifact check; not scientific approval.
python teams/05-architecture/harness/check_week2.py teams/05-architecture/configs/week2/t1.yaml --resolution teams/05-architecture/configs/week2/smoke_resolution.yaml --arm teams/05-architecture/configs/arms/exp1/lr_1e-3.yaml --tokenizer "$G5_CACHE/tokenizer_v0.json" --byte-table "$G5_CACHE/tables/raw_table_P32.npz"
python -m unittest discover -s teams/05-architecture/tests -p 'test_week2*.py' -v
```

## Development smoke (same executable as experiments)

Provide DIFFERENT train/eval JSONL fixture files. CPU results are correctness
checks only. Use fresh output directories; --no-checkpoint is allowed only in smoke.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
python teams/05-architecture/harness/train_week2.py --config teams/05-architecture/configs/week2/t1.yaml --arm teams/05-architecture/configs/arms/exp1/lr_1e-3.yaml --tokenizer "$G5_CACHE/tokenizer_v0.json" --byte-table "$G5_CACHE/tables/raw_table_P32.npz" --train-data /absolute/train_fixture.jsonl --heldout-data /absolute/eval_fixture.jsonl --out /absolute/new_run_a --device cpu --seed 1234 --smoke --smoke-steps 3 --smoke-seq-len 8 --smoke-batch-size 1 --no-checkpoint
```

Repeat into new_run_b; compare losses.txt AND total_losses.txt. They contain exact
Python hexadecimal float values. Compare summary final_model_sha256 too; timestamps,
throughput/memory and checkpoint serialization are not byte-repeatability targets.
CPU/GPU traces need not match each other; paired runs must match on the same setup.

For resume, keep --smoke-steps fixed for the whole schedule, stop with --stop-after 1
without --no-checkpoint, then repeat the SAME config/arguments into a fresh output
with --resume paused/checkpoint.pt. Resumed logs include prior numerical history.
Only load trusted self-produced checkpoints. Model, optimizer, sampler order/offset,
CPU/CUDA/Python/NumPy RNG and history are saved and identity checked. Constant LR
has no scheduler state. Resume refuses changed code/config/data/artifacts/software/device.

## Actual experiment command (only after approvals and data arrive)

```bash
python teams/05-architecture/harness/train_week2.py --config teams/05-architecture/configs/week2/t1.yaml --arm teams/05-architecture/configs/arms/exp1/lr_1e-3.yaml --resolution /absolute/agreed_baseline.yaml --tokenizer "$G5_CACHE/tokenizer_v0.json" --byte-table "$G5_CACHE/tables/raw_table_P32.npz" --train-data /absolute/released_train.jsonl --heldout-data /absolute/heldout_v1.jsonl --heldout-report /absolute/heldout_provenance.json --device cuda --seed 1234 --out /absolute/exp1_lr1e3_seed1234
```

Repeat approved arms/seeds. Do not use smoke overrides in experiment results.
T2/T3 require larger-device feasibility checks; meta construction is not proof
of full-context training. This runner has no multi-GPU backend. A Kaggle T4
cannot meet the native-BF16 protocol as written; request suitable hardware or get
an explicit protocol amendment instead of silently changing precision.

## JSONL and BPB policy — awaiting data-owner agreement

- One UTF-8 document per line: {"id":"unique-id", "text":"unaltered text"}.
- Heldout quality input requires IDs; duplicate IDs fail. TXT treats the whole file
  as one document. Train JSONL may omit IDs for compatibility but text must be a string.
- Each document begins with actual BOS as CONTEXT. Every text token, including its
  first token, is a scored target. BOS, JSON syntax, IDs and line separators are not.
- No appended structural EOS target. Literal special strings already in source
  text are treated according to actual tokenizer mapping/bytes; none are silently
  removed by a blanket special-ID mask.
- Long documents use nonoverlapping target windows. The next window receives the
  preceding token as initial context, and position indices restart in the independent
  window. Every text token/byte is scored exactly once. Windows never mix documents.
- Right padding has target -100 and zero counted bytes. Input positions are the
  lead's nominal seq_len*batch budget; scored tokens/bytes are also reported. Short
  documents create padding; this is NOT a packing-throughput claim. Keep policy and
  data order identical across paired arms; negotiate packing if the budget definition changes.
- BPB = summed text next-token NLL / ln(2) / corresponding raw UTF-8 text bytes.
  PPL = exp(summed NLL / scored tokens). Never include MTP/router objectives.
- Evaluation uses eval/no_grad, full heldout, float64/Python sum accounting and restores
  model train mode and RNG states. No batch-mean BPB averaging.
- Exact-document train/holdout overlap is rejected. This does NOT replace G9 fuzzy
  contamination checking or prove broader training-data cleanliness.

## Data-owner provenance interface

Alongside results/heldout_v1.sha256 and original G9 output, provide a small JSON
adapter with heldout_sha256, fingerprint_set_id, scope="full", matches=0 and
 docs_checked equal to the JSONL document count. These must describe a completed
G9 check, not be filled from assumptions. Keep original command, stderr summary,
flagged-doc output and manifest as authoritative evidence; the adapter does not
perform or certify G9's check. Never substitute tokenizer-fertility holdout hashes.

## Output heads and parameter accounting

Both implemented modes retain Kronecker INPUT embeddings:
- untied_dense: independent [V,d] head (smoke default); not tied baseline approval.
- projected_ke2_tied: E=C(raw_bytes) P^T for input and logits=h E^T for output;
  one projection shared by both paths. No independent head parameter. This is one
  provisional tying interpretation, NOT an approved EXP-5 design.

Sparse closed-form projection matches the normalized fixed G4 code mathematically;
FP32 reduction order differs from dense reference. Tests check outputs and projection
gradients against an independent FP64/dense reference. Head weights are regenerated
per forward (no stale detached cache), in checkpointed chunks to avoid V x 8192 storage.
Performance of this reference is not a fused-kernel claim.

See results/harness_week2/parameter_counts.json. Ordinary table-tied analytical
counts round to instructor labels; KE untied adds its projection, while projected
KE tying removes independent dense head parameters. Do not change widths/layers
to force labels. Ordinary table input is NOT silently implemented as the KE baseline.

## Logging and owner boundaries

Native JSONL flushes every 10 steps and closes on exit. Optional --logger-factory
module:function returns writer(out_dir) with write(row), flush(), close(). The
adapter must write under its own subdirectory/file, not overwrite native metrics.jsonl.
G8 supplies the adapter and API agreement; external integration is pending until tested.

loss/loss_ntp retain NTP meaning, loss_total is optimized objective, loss_mtp is null
when off, mtp_weight explicit. gpu_alloc_gb remains GiB. gradient_norm is pre-clip;
gradient_clipping_applied compares it to threshold. val/nll_nats, val/utf8_bytes,
val/scored_tokens, val/bpb and val/perplexity describe separate heldout evaluation.
Timing is the synchronized full accumulation/update, including checks; not a clean
G6 performance baseline. No calibrated alarms or expert-load dashboard claimed.

Lead owns baseline approval/plan. Data owner owns released holdout/G9 clearance.
EXP-5 owner owns head-design agreement; G5 harness integrates it. Experiment owners
supply arm-specific mechanisms. Native components let G5 work independently while
remaining comparable to G6 through explicit config/model identity.
''',encoding='utf8')
(T/'docs/HARNESS_OPEN_ITEMS.md').write_text('''# Open items before Monday sign-off

- Lead: reversibility, MTP/objective, SwiGLU bias, RoPE theta/full-head policy,
  normalization and KE output tying; actual confirmation reference required.
- G3: confirm exact v0 (not silently v0.1/v2).
- G4: acknowledge matching v0 table rebuilt with provider builder or deliver artifact;
  confirm projected-code/head contract. Existing baseline NPZ is rejected.
- Data owner: final released holdout, rebuild manifest, hash, full-set G9 evidence;
  agree BOS/window/byte policy. Training mixture also still needs lead confirmation.
- G8: actual writer adapter and integration test. Native JSONL is not that integration.
- EXP-2: Muon backend/parameter-group interface not implemented in this baseline.
- Attention owner: approved alternative mechanisms not implemented by eager-GQA baseline.
- T2/T3: actual full-context GPU forward/backward/performance still require suitable hardware.
- G6: consume the same native model or demonstrate equivalence before attaching its timings.

No quality result, approved baseline, real heldout hash or experiment winner is
fabricated. config_v1.yaml/decisions.md remain lead-owned and are not generated here.
''',encoding='utf8')
print('Wrote setup, run instructions, implementation boundaries and open-items checklist')
