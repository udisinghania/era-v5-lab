# Harness contribution on top of the lead's PR

## Ownership and source of truth

- Lead snapshot inspected: d15edd8.
- PR #180 is merged. Reconcile the d15edd8 arm-pinning follow-up on the target branch before opening this PR.
- configs/arms/*.yaml and configs/arms/exp1/*.yaml remain lead-owned and unchanged.
- No competing configs/week2/t1.yaml, t2.yaml or t3.yaml exist in this candidate.
- configs/week2/runtime.yaml contains harness mechanics and the plan's run-budget
  contract, not duplicated model dimensions. Open choices remain separate.

## How loading works

1. Select ONE lead file with --config, e.g. configs/arms/exp1/lr_1e-3.yaml.
2. Merge its G5-only parent chain down to t1.yaml/t2.yaml/t3.yaml.
3. Stop BEFORE that profile's inherit into G6 base.yaml. Do not load G6 defaults.
4. Read width/layers/heads/context/vocabulary/experts/batch/dtype/seed from those
   explicit G5 declarations. Missing dimensions fail, rather than being invented.
5. Expert width comes from model.moe.ffn_hidden if provided, otherwise the lead's
   existing intended.instructor_expert_ffn. Conflicting widths or ratios fail.
   Null mlp_ratio in T2/T3 is not converted into G6's ratio 4.
6. Add harness-only runtime mechanics and separately resolved baseline choices.
   A resolution cannot overwrite a choice explicitly declared by the lead.
7. Validate, record all source hashes, and reject unsupported algorithms.

Changing a canonical arm changes the resolved run. Changing G6 base defaults does
not change the native model. Tests cover both directions. The adapter recognizes
the current G5 field contract; a newly merged unsupported field fails visibly so
we can review/update its implementation rather than silently ignoring it.

## Budget contract

The current lead configs do not encode steps/time caps for every profile. Therefore
runtime.yaml records the values from the inspected plan: T1 245 steps/30 min,
T2 1221/90 min, T3 1221/120 min. Batch, context and seed remain in lead configs.
An explicit G5 run override is used; a leaf intended.max_time_min is honored too.

The plan's UTF-8/LF-normalized SHA256 is pinned (Windows CRLF and Linux LF agree). If plan_v1.md changes after merge, loading
stops and asks for contract review. Compare actual plan changes, update only the
reviewed budget contract/hash and rerun tests. Do not bypass by blindly copying a
new hash or claim the old snapshot is the merged contract. A formatting-only change other than line endings
can trigger the same deliberate review guard.

## Fixed baseline and open choices

Runtime implements the instructor's GQA/RoPE/SwiGLU and tied KE requirements.
Projected-code tying means input E=C(raw_bytes)P^T and output logits=hE^T, with one
shared learned projection. The exact G4/G5 formulation remains to be confirmed;
no independent primary LM head is created in this mode.

RoPE theta, norm epsilon, expert bias, precise KE tying and scoring-policy
approval remain unresolved. smoke_resolution.yaml gives explicit development-only
values, with tying ON. Actual quality runs require the recorded agreements and
cleared holdout provenance. Only bias-free experts, eager GQA and no router-bias
controller are currently executable. Unsupported true reversibility, Muon or
alternative attention does not silently fall back to a different implementation.

An untied head is not an accepted baseline. It is available only with explicit
EXP-5/T2 intent plus matching head configuration and ordinary approval gates.
EXP-5 owner/G4 must agree that design before a result-bearing run.

## Files in this contribution

- harness/train_week2.py: native runner, while accepted train.py stays unchanged.
- harness/check_week2.py: new runtime/artifact preflight, separate from check_config.py.
- harness/week2/config.py: adapter, conflict checks and provenance.
- harness/week2/artifacts.py: v0 pin, G4 raw-table/hash and all-token byte checks.
- harness/week2/data.py: document-isolated JSONL/TXT windows and deterministic sampler.
- harness/week2/model.py: KE/GQA/RoPE/SwiGLU/sparse expert reference implementation.
- harness/week2/evaluation.py: heldout NLL/UTF8 byte sums, BPB/PPL, preserved RNG/mode.
- harness/prepare_week2_data.py and verify_week2_data.py: reproducible real-data tools.
- configs/week2/runtime.yaml: no model sizes; plan-linked harness contract.
- configs/week2/*resolution.yaml: pending/development choices only.
- tests/test_week2*.py: mathematical, gradient, artifacts, data and adapter checks.

## Run from lab repository root

Keep an existing working CUDA/PyTorch install. Requirements are in
harness/requirements-week2.txt. No transformer_lens/sae_lens or G6 imports.

```bash
# Pending baseline: expected nonzero with clear diagnostics.
python teams/05-architecture/harness/check_week2.py teams/05-architecture/configs/arms/t1.yaml
# Development config: exact lead LR arm + explicit provisional tying choices.
python teams/05-architecture/harness/check_week2.py teams/05-architecture/configs/arms/exp1/lr_1e-3.yaml --resolution teams/05-architecture/configs/week2/smoke_resolution.yaml
python -m unittest discover -s teams/05-architecture/tests -p 'test_week2*.py' -v
```

Add --tokenizer PATH --byte-table PATH together to preflight against real v0
artifacts. Both are external; no large assets belong in this PR.

## Real-data preparation

The existing pilot was fully rebuilt and verified under tokenizer v0 in
outputs/team5-pilot-tokenizer-v0-2026-11-01 (outside this candidate). It contains
31,664,159 train and 2,694,054 validation content tokens, matching raw table,
manifest, verification and plain JSONL with id/text. Do not copy it into Git.
This historical split is an engineering candidate; person2 supplies official
released-data holdout and G9 full-set zero-match evidence. Source/license mixture
still needs lead approval. Data tokens do not depend on head tying.

```bash
python teams/05-architecture/harness/prepare_week2_data.py --source /absolute/original-pilot --tokenizer /absolute/tokenizer_v0.json --byte-table /absolute/raw_table_v0_P32.npz --out /absolute/empty-new-data
python teams/05-architecture/harness/verify_week2_data.py /absolute/new-data --source /absolute/original-pilot
```

## Bounded real-data smoke command (next integration check, not yet run here)

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
python teams/05-architecture/harness/train_week2.py --config teams/05-architecture/configs/arms/exp1/lr_1e-3.yaml --tokenizer /absolute/data/artifacts/tokenizer_v0.json --byte-table /absolute/data/artifacts/raw_table_v0_P32.npz --train-data /absolute/real_train_slice.jsonl --heldout-data /absolute/separate_real_validation_slice.jsonl --out /absolute/fresh-output --device cpu --seed 1234 --smoke --smoke-steps 3 --smoke-seq-len 8 --smoke-batch-size 1 --no-checkpoint
```

The native loader currently holds token windows in RAM; use a bounded, reproducibly
selected real-text slice for integration checks. Do not suggest this command
stream-loads the entire 31M corpus. Quality runs retain the full profile and budget.
No 100M/DDP implementation is claimed here; it is outside the Monday baseline.

## Scoring and logger interfaces

JSONL: unique id + exact UTF-8 text per document. Every text token is scored using
BOS context for its first token; long documents use nonoverlapping target windows
with previous-token context at the next boundary. Right padding contributes no
loss/bytes. No appended EOS training target in this JSONL path. Confirm policy with
data owner. BPB=sum next-token NLL / ln(2) / corresponding raw text bytes; auxiliary
MTP is excluded. NLL, bytes and scored token count are logged alongside BPB/PPL.
Evaluation restores model mode/RNG; no batch-mean BPB averaging.

Exact train/holdout text overlap is rejected, but this is not G9 fuzzy clearance.
Data-owner report adapter binds heldout_sha256, fingerprint_set_id, scope=full,
matches=0 and docs_checked. Keep original G9 outputs/manifest as authoritative.

Native metrics flush every 10 steps. Optional G8 factory uses write/flush/close and
must write separately from native metrics.jsonl. G8 integration is pending. Loss
aliases retain NTP meaning, loss_total is the actual objective, and gpu_alloc_gb
retains GiB units. Temporal alarm calibration is not claimed.

## Verification boundaries

Current tests cover architecture/gradient and adapter behavior; provenance is
recorded under results/harness_on_lead. Previous full-model runtime evidence from
older candidates is NOT copied or labelled fresh for this refactor. Full-vocabulary
real-data tied execution, GPU repetition, and official holdout/logger integration
remain the next checks. Meta construction does not prove T2/T3 GPU feasibility.

## Parameter labels versus implemented tying

Meta construction from canonical arm dimensions gives projected-KE-tied counts
24,526,080 / 169,943,552 / 307,643,520 for T1/T2/T3 with MTP off. These are not
56M/233M/386M labels. Sharing the KE projection removes an independent dense head;
this is why the precise tying formulation needs agreement. Do not resize profiles
to force parameter labels. Actual counts and construction scope are recorded in
profile_construction.json; no full GPU feasibility is inferred.

Lead confirmation: MTP and reversibility are off; MTP weight remains unset/inactive. Timing LR 0.001 is not a quality-run winner.

## Parameter labels versus implemented tying

Meta construction from canonical arm dimensions gives projected-KE-tied counts
24,526,080 / 169,943,552 / 307,643,520 for T1/T2/T3 with MTP off. These are not
56M/233M/386M labels. Sharing the KE projection removes an independent dense head;
this is why the precise tying formulation needs agreement. Do not resize profiles
to force parameter labels. Actual counts and construction scope are recorded in
profile_construction.json; no full GPU feasibility is inferred.
