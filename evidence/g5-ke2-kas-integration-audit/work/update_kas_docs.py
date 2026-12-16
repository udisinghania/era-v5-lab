from pathlib import Path

root = Path(r'D:\github_repos\era-v5-lab\teams\04-ke2')
adapter = root / 'trainer_adapter.md'
shape = root / 'output_shape.md'
old_adapter = adapter.read_text(encoding='utf-8')
old_shape = shape.read_text(encoding='utf-8')

adapter_intro = '''# KE2/KAS trainer adapter note

The contract between Team 4 (KE2) and Team 5 (Architecture). Status: 24 Nov 2026,
G5 #717 implementation using the public [#765 fixture contract](fixtures/kas_v2/README.md).
The dry run 1 implementation and evidence are retained below as V1 history.

## Implemented KAS V2 path

Select `model.head_mode: kas_v2`; `dryrun2.yaml` and `kas_v2_smoke.yaml` select this path.
Arms without this setting retain the V1 input codec and dense untied head. This is a new model
configuration, not an automatic conversion of a V1 checkpoint.

| Item | Implemented contract |
|---|---|
| Fixed codec | Shared deterministic `G` (256, 64) and `Phi` (32, 32) from the hash-verified #765 fixture; `d_c = 64`, `L_max = 32`, `D = 2048` |
| Raw bytes | Existing p1536 raw table and true lengths; no `decode([id])`, empty-token substitution or truncation. Missing tokenizer IDs retain `VocabHoleError` semantics in the artifact loader |
| Position code | `M_pos[:, p] = G[b_p] / sqrt(L)` for `p < L`, zero afterwards; no z-normalization |
| Input code | `K = (M_pos @ Phi).reshape(2048)`, row-major over channel and frequency |
| Input projection | Independent bias-free `Linear(2048, d_model)`, normal initialization with std `2048**-0.5`; training projects byte occupancy without materializing the full vocabulary code table |
| Output projection | Independent `head.W_out` (d_model, 2048), same initialization std; output scores use the position domain, with **no Phi applied** |
| Output terms | Length-indexed `head.beta` (33,), trainable `head.unigram` (V,), `head.tok_u` (V, 64), and `head.tok_c` (64, d_model) |
| Parameter roles | All five output parameters under `head.*`; input projection under `embedding.projection.*`. Baseline optimizer assigns both sets to AdamW |
| Tokenizer | p1536, V = 131072, SHA-256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b` |
| Special IDs | EOS 130822, BOS 130725, PAD 130726, UNK 130727; ID 36 is not EOS. PAD is not a scored target |

`KASCodec`, `KASInput` and `KASHead` live in
`teams/05-architecture/harness/week2/kas_v2.py`; `LanguageModel` selects them in `model.py`.
The public #765 fixture files are a runtime dependency for the fixed codebook and must be present on the job host.

For final-normalized hidden rows `h`:

```text
S = (h @ head.W_out).reshape(..., 64, 32)
logits[..., v] = head.beta[L_v] * <M_pos[v], S> + head.unigram[v]
                + (h @ head.tok_c.T) @ dropped_tok_u[v]
```

The constructor remains `LanguageModel(m, rows, lengths)`. `head(hidden)` accepts selected hidden rows
or batched sequences and returns full-vocabulary logits; `head.out_features = 131072` for p1536.
Input/output projections are untied. `hidden_from_embeddings` remains available to the recipe owner.

### Prior and dropout

The default prior uses the verified raw #719 counts from
`teams/03-tokenizer/counts/p1536_counts.json` (LF-normalized SHA-256
`0768b5982825645a796abc76ec23c737837cfacc8f6b089335e5ce5446def3a6`).
Initialize `log((counts + 1) / (N + V))`, subtract its vocabulary mean, and store a trainable float32
parameter. All 9702 zero-count IDs receive the add-one floor. `kas_prior.add_eos_per_document`
defaults to false; adding one EOS per document is an explicit adaptation, not an implicit default.
Checkpoint identity records the fixture hash, verified prior provenance and policy.

On every training forward of the head, draw one `(V, 1)` mask with keep probability 0.95 and
use `tok_u * mask / 0.95`. Only the rank-64 token rows are dropped. Each accumulation microbatch
gets a fresh mask; evaluation consumes no dropout RNG. The current trainer does not recompute the
head during backward. Any future activation-checkpoint/reversible path must preserve the same mask
when recomputing a forward, as required by #765.

### Local validation and remaining checks

On CPU, 21 tests passed across `test_week2_kas_v2.py`, `test_week2_kas_terms.py` and
Team 4's `test_kas_v2_fixture.py`. Coverage includes float64 codes/embeddings/logits and fixed-mask
dropout at 1e-10 absolute tolerance, fused fp32 logits at the fixture's row-relative tolerance,
input/head gradients, both canonical full-p1536 fp32/bf16 code fingerprints, actual-head AdamW
membership, strict model reload, step-zero and committed checkpoint/resume, and Team 9 native
weight loading with the seeded probe contract. The fingerprint check constructs canonical codes
on CPU; it does not establish CUDA/bf16 training parity.

CUDA/bf16 training, the full Team 9 watcher/scoring job, and G5 KAS V2 folded export remain to be
validated. Historical V1 fold measurements below and G4's related export evidence are not a
validation of the G5 V2 exporter. No V1-to-V2 checkpoint conversion is implemented.

'''
adapter_text = adapter_intro + '## The byte table\n' + old_adapter.split('## The byte table\n', 1)[1]
adapter_text = adapter_text.replace('## The code\n', '## Historical V1 code (dry run 1)\n', 1)
adapter_text = adapter_text.replace('## Numerics and training settings\n', '## Historical V1 numerics and training settings\n', 1)
adapter_text = adapter_text.replace('## Evidence\n', '## Historical V1 evidence\n', 1)
adapter_text = adapter_text.replace('## How to check\n', '## How to check\n\n```bash\npython -m pytest teams/05-architecture/tests/test_week2_kas_v2.py \\\n  teams/05-architecture/tests/test_week2_kas_terms.py \\\n  teams/04-ke2/tests/test_kas_v2_fixture.py -q\n```\n\nThe artifact checker also applies to the selected arm:\n', 1)
tail_start = adapter_text.index('3. Superseded 21 Nov')
adapter_text = adapter_text[:tail_start] + '''3. Implemented locally: selected untied KAS V2 codec/head under `head_mode: kas_v2`, using the
   public #765 contract. See the current contract and validation above; #717 remains a draft.
4. Remaining: CUDA/bf16 training, full watcher/scoring validation and V2 fold/export verification.
   The old predicted-vector cosine-decoder/tau investigation is historical and is not the KAS logits path.
'''

start = old_shape.index('## Approved 2,048-wide migration')
end = old_shape.index('## Shape\n')
shape_intro = '''## Implemented KAS V2 integration (24 Nov 2026, G5 #717)

The G5 implementation now follows the public [#765 contract](fixtures/kas_v2/README.md).
Select `model.head_mode: kas_v2`; `dryrun2.yaml` and `kas_v2_smoke.yaml` select it. Existing arms
without this setting retain V1.

| Component | Shape / rule |
|---|---|
| Raw table | `(131072, 32)` uint8 bytes and `(131072,)` lengths; tokenizer raw bytes, never decoded text |
| Fixed codec | `G` (256, 64), `Phi` (32, 32), `d_c = 64`, `L_max = 32`, `D = 2048`; constants supplied by #765 |
| Position matrix | `M_pos[v]` (64, 32), column `p = G[b_p] / sqrt(L_v)` for `p < L_v`, zero otherwise |
| Input code | `K_v = (M_pos[v] @ Phi).reshape(2048)` in channel/frequency row-major order; no z-normalization |
| Input projection | `embedding.projection.weight` (d_model, 2048), bias-free; output `(B, T, d_model)` |
| Output projection | `head.W_out` (d_model, 2048), independent of the input projection |
| Position-domain scores | `S = (h @ head.W_out).reshape(..., 64, 32)`; no Phi applied on output |
| Logits | `(B, T, 131072)`, or `(N, 131072)` for selected rows; `head.out_features = 131072` |

The input and head use byte-occupancy projections rather than allocating the complete vocabulary
code table during training. Tokens must have true lengths in 1..32; longer or empty rows are rejected,
and artifact validation preserves `VocabHoleError` for missing IDs. Special-token bytes remain distinct;
PAD is excluded from scored targets.

The output adds `head.beta[L_v] * <M_pos[v], S>`, the centered add-one `head.unigram[v]`, and the
rank-64 term `(h @ head.tok_c.T) @ head.tok_u[v]`. A fresh inverted 5% row mask applies only to
`tok_u` on each training head forward, including each accumulation microbatch; evaluation disables it.
See [trainer_adapter.md](trainer_adapter.md) for prior provenance, the explicit optional EOS policy
and parameter initialization.

### KAS V2 checkpoint keys

A native `checkpoint.pt` stores model tensors under `"model"`. The KAS-specific tensors are:

| Key | Shape / initial dtype |
|---|---|
| `codec.G` | (256, 64), fixed float64 buffer |
| `codec.Phi` | (32, 32), fixed float64 buffer |
| `embedding.rows` | (131072, 32), uint8 buffer |
| `embedding.lengths` | (131072,), int64 buffer |
| `embedding.projection.weight` | (d_model, 2048), float32 trainable |
| `head.W_out` | (d_model, 2048), float32 trainable |
| `head.beta` | (33,), float32 trainable |
| `head.unigram` | (131072,), float32 trainable |
| `head.tok_u` | (131072, 64), float32 trainable |
| `head.tok_c` | (64, d_model), float32 trainable |

The model owns the fixed codec once. Head occupancy indices, offsets and scales are derived
nonpersistent buffers rebuilt from the verified byte table. The trainer records the fixture hash and
prior provenance/policy in checkpoint identity. Construct with the saved model configuration and the
same verified artifacts before strict loading. V1's `head.weight` and 8192-wide input projection are
not KAS V2 keys; no automatic V1 checkpoint conversion is provided. MTP, if enabled separately,
retains its existing `mtp_head.weight` contract.

### KAS V2 export boundary and validation

In evaluation, the public equations imply a normal input embedding table and an affine output head:

```text
E[v] = K_v @ embedding.projection.weight.T
output.weight[v] = head.beta[L_v] * (M_pos[v].reshape(2048) @ head.W_out.T)
                   + head.tok_u[v] @ head.tok_c
output.bias[v] = head.unigram[v]
```

This is the export identity, not an implemented or validated G5 exporter. The output must retain its
unigram bias, and folding must run with vocabulary dropout disabled. G4 links separate V2 fold evidence
in the #765 README (era-v5-ke2 #12); the existing V1 export script and measurements below do not
establish G5 V2 export correctness. Team 12 must validate its V2 fold against the integrated model.

Local CPU validation: 21 tests passed across the G5 KAS V2, unigram/dropout and G4 fixture suites.
This includes float64 fixture parity at 1e-10 absolute tolerance, fused fp32 logits at the specified
row-relative tolerance, gradients, both full-p1536 canonical fp32/bf16 code hashes, actual-head AdamW
membership, strict reload, step-zero/committed resume and Team 9 native loading/probe compatibility.
Canonical code hashes are computed on CPU; CUDA/bf16 training, full watcher/scoring and G5 V2
folded export remain unvalidated. Recomputed head forwards must reuse their original dropout mask
if activation checkpointing or reversible recomputation is added later.

## Historical V1 shape (dry run 1)
'''
shape_text = old_shape[:start] + shape_intro + old_shape[end + len('## Shape\n'):]
shape_text = shape_text.replace('## Settings\n', '## Historical V1 settings\n', 1)
shape_text = shape_text.replace('## Properties of the code\n', '## Historical V1 code properties\n', 1)
shape_text = shape_text.replace('## Parameter count (input side)\n', '## Historical V1 input parameter count\n', 1)
output_start = shape_text.index('## Output side\n')
export_start = shape_text.index('## Export: fold into a normal embedding table (for G12)\n')
shape_text = shape_text[:output_start] + '''## Output side

The capstone path is the untied KAS V2 head described above, selected as `a10_kas_tokdrop`
(TSAI, 21 Nov; untied correction #702). Its codec dimensions and equations are settled by TSAI's
23 Nov migration decision and the public #765 fixture; those are no longer open integration questions.
Dry run 1 used an untied dense `nn.Linear(d_model, 131072, bias=False)` with KE2 only on input.

''' + shape_text[export_start:]
shape_text = shape_text.replace('## Export: fold into a normal embedding table (for G12)\n', '## Export: fold into a normal embedding table (for G12)\n\n**Historical V1 implementation and evidence.** The remainder of this export section concerns dry run 1.\nUse the KAS V2 keys and export boundary above for the new head; the V1 script is not validated for V2.\n', 1)
shape_text = shape_text.replace('Both P values are supported; P = 32 is recommended and is the path dry run 1 trains (#475).', 'Both P values are supported by the historical V1 codec; P = 32 is the path dry run 1 trains (#475).\nThe selected KAS V2 codec fixes L_max = 32 and D = 2048, as described below.', 1)

assert 'pending its\nsupported public integration contract' not in adapter_text
assert 'The codec/head integration is pending' not in shape_text
assert adapter_text != old_adapter and shape_text != old_shape
for path, content in ((adapter, adapter_text), (shape, shape_text)):
    with path.open('w', encoding='utf-8', newline='\n') as handle:
        handle.write(content)
    print(path)
