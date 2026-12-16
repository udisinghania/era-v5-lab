# Existing pilot corpus retokenized with tokenizer v0

## Purpose

Real-text engineering candidate for the G5 Week-2 harness. This is NOT person2's
approved heldout, not a new training-mixture approval, and not a completed full-G9
clearance. No model training is performed by the rebuild.

## Contents

- train.jsonl / validation.jsonl: original text, sources, language/domain/license,
  record/group IDs preserved; adds id=record_id and recalculates token metadata.
- *.tokens.uint32.bin: little-endian uint32, one structural EOS appended per
  document. content_tokens excludes it; stored_tokens includes it. Offsets are
  measured in token elements, not bytes. JSONL raw text has no inserted BOS/EOS.
- artifacts/tokenizer_v0.json and raw_table_v0_P32.npz: exact pinned tokenizer and
  matching table locally reproduced with G3/G4 provider builders.
- manifest.json: identities, split counts, byte/token statistics, source/mixture,
  output hashes, original limitations and provenance.
- verification.json: independent checks; absence means verification not complete.

JSONL supports the native harness directly. Do not reinterpret the flat binary
as one document or use its appended EOS length as the BPB text denominator.

## Identity and weight tying

Tokenizer SHA256:
2de039f20d17afd17615095c406c43087359673b767ed0fe2c480b995f2af8e5

G4 table is bound to that tokenizer and is checked against every token's raw
bytes. The tokenizer is original v0, not baseline or v0.1/v2. Character content,
split membership and sampling mixture are not changed.

Weight tying belongs to the MODEL, not the dataset. Use the explicit
configs/week2/tied_ke_resolution.yaml for tied-KE development. That shares the
projected input-code representation with primary output scoring. Its exact
baseline/head agreement is still pending; don't label a smoke run approved.

## Rebuild and verify (from the lab repository root)

```bash
python teams/05-architecture/harness/prepare_week2_data.py --source /path/to/original/team5-pilot-data-v0 --tokenizer /path/to/tokenizer_v0.json --byte-table /path/to/raw_table_v0_P32.npz --out /path/to/empty/new-dataset
python teams/05-architecture/harness/verify_week2_data.py /path/to/new-dataset --source /path/to/original/team5-pilot-data-v0
```

Requires numpy and tokenizers; no GPU or model weights. Keep existing raw source
files to reproduce the same text and splits. File hashes are pinned in manifests;
this does not certify source quality, rights or benchmark cleanliness.

## Required next steps for formal Week-2 use

- Lead approves training sources/mixture and retained source-license provenance.
- Full G9 fingerprint check, retaining original command/log/set identity.
- Use person2's released-data holdout for official BPB; this historical validation
  split is only an engineering evaluation candidate until separately approved.
- No automatic Kaggle upload. These large data/artifact files are not Git PR files.
