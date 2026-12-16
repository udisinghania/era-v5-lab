# Team 5: multilingual pilot dataset v0

Prepared 25 October 2026 for a **100M-parameter model**. No training has started. This is a research-pilot candidate, not an independently certified clean corpus.

## Size

- Train: **31,664,159 content tokens**, 200,530 documents.
- Validation: **2,694,054 content tokens**, 5,729 documents.
- Stored token arrays append one EOS (ID 36) per document: 31,864,689 train IDs and 2,699,783 validation IDs.
- Tokenizer: local BrahmicTokenizer-131K; artifact SHA256 is in manifest.json.
- Content-token counts exclude EOS. A corpus of 31.66M tokens is distinct from a 100M-parameter model and from a 100M-token training budget.

## Mixture

| Category | Content tokens | Share |
|---|---:|---:|
| English general + long documents | 13,594,913 | 42.93% |
| Indic languages | 7,885,590 | 24.90% |
| Python code | 5,859,142 | 18.50% |
| Math/science-labeled text | 4,324,514 | 13.66% |

## Indic coverage

| Language | Training content tokens |
|---|---:|
| Hindi | 2,886,044 |
| Assamese | 499,998 |
| Bengali | 499,863 |
| Gujarati | 499,874 |
| Kannada | 499,995 |
| Malayalam | 499,995 |
| Marathi | 500,000 |
| Odia | 499,986 |
| Punjabi | 499,999 |
| Tamil | 499,999 |
| Telugu | 499,837 |

The ten non-Hindi languages together add 4,999,546 training tokens. Each has approximately 10,000 additional held-out content tokens. Existing Hindi contributes 2,886,044 tokens. Languages retain source metadata labels; no full fluent human review is claimed.

## Source selection

- Base text comes from the previously audited Session 13 raw train pool.
- Added Indic text comes from D:/ERAv5/Week_4/twm_pilot_500k_v1/pretraining_split/twm_train.
- Extracted only target-language sentences from the final TWM representation. Removed structural state/action/observation and language markers through parsing; did not include English translation prompts or treat earlier estimated token counts as Brahmic counts.
- Preserved the existing Week 4 train/validation assignment by English hub. Sampled from finalized outputs, not staging, abandoned attempts, debug samples or golden proxies.
- Left out Session 13 agentic/function-calling and GSM8K reasoning lanes, plus its small older Samanantar translation subset, for this base-pretraining candidate. They remain unchanged in their original folders.
- Selected with seed 42 and near-equal token caps across added languages; no document repetition to inflate the corpus. All source files remain unchanged.

## Split and reference checks

- Blocked all Week 4 validation hub IDs and target text hashes from new training additions.
- Blocked prior validation text hashes/group IDs. Compared new English hubs against prior validation exact hashes and normalized 13-word phrases.
- Screened against local Week 4 GSM8K-test/ARC-Challenge-test proxy questions using normalized 13-word phrases and shorter 5-12 word references. Proxies were never added to training.
- Removed 197 exact duplicate/held-out candidate translations; skipped 13 English hubs with reference overlap. This does not establish which reference or semantic equivalence for every skipped hub.
- Verified zero train/validation exact-text hash or group-ID overlap; verified unique normalized text hashes within each split.
- Verified all token IDs are within the vocabulary, all document offsets/counts/EOS values agree, and 256 seeded reservoir records from each split retokenize to the stored IDs. Data file hashes match the manifest.
- These are structural and bounded-reference checks. Near duplicates, semantic contamination, all benchmark overlaps and all language judgments remain outside the guarantee.

## Files

- train.jsonl.gz and validation.jsonl.gz: text, language/domain/source/licence, record/group IDs, normalized content hash, token offsets and counts.
- train.tokens.uint32.bin and validation.tokens.uint32.bin: little-endian uint32 IDs, EOS after each document.
- manifest.json: mixture, provenance, source paths, selection/check details and hashes.
- validation_checks.json: completed structural verification.
- build_candidate.py and verify_candidate.py: reproducible procedures using original source paths; builder fails rather than overwrite an existing build. Run from the original workspace with sources available, choosing a new output path for rebuilding.

The arrays are not context-packed batches. The training loader must honor document offsets, apply the agreed document-attention policy, exclude padding from loss and record data-order/resume state. Do not let a naive flat-array loader silently change these semantics.

## What remains missing

- Code coverage is still Python-only. More code languages are optional for the first harness pilot, but needed before claiming broad coding coverage.
- Science/math is primarily OpenWebMath; Wikipedia adds general knowledge. There is no separately verified balanced physics/chemistry/biology pool.
- Added Indic records are mostly parallel-corpus sentences. They improve language/script exposure, not long-form original Indic document coverage.
- Coverage does not include every Indic language; e.g. Sanskrit, Nepali and Urdu are not newly supplied by these 11-language sources.
- Earlier normalization cannot restore upstream lost characters. Further cleaning rules require their own protected examples and harm tests.

## Licence and release status

Week 4 manifest labels Samanantar material **CC-BY-NC-4.0 / ADMITTED-NC**. This provenance is preserved on every added record. Do not describe the combined candidate as unrestricted. For a release requiring different source eligibility, replace this subset with suitable source data and rebuild; no blanket clearance is claimed for other source licences either.

## Next step

Use this candidate for an initially short, reproducible harness check after model/embedding implementation and explicit training authorization. No expansion to 20B tokens is required. This prepares data only; the current training-harness draft still needs Kronecker-only/Brahmic and 100M-model implementation.
