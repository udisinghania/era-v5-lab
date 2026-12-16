# G5 week-1 handoff

Instructor instructions supplied 25 October 2026 are authoritative. Deliver configs/config_v0.yaml, harness/check_config.py, harness/train.py, configs/tiny_v0.yaml and experiments/plan_v0.md, plus the small code dependencies used by the harness.

## G7 — 27 October

Config values are ordinary YAML defaults with inline source comments. The production model/codec sizing fields are intentionally null until G4/TSAI inputs arrive. Parsing YAML is safe; attempting to allocate a final model from null sizes is not supported. check_config.py reports those missing values explicitly, with exit 1; it currently reports no missing source comments. After sizes arrive on 31 October, fill values AND source comments, then require exit 0. Do not weaken the checker to manufacture a pass.

## G6 — 27 October

train.py is the runnable tiny MoE entry point. model.py exposes embedding, attention, MoE expert and output-head modules for performance/correctness hooks. data.py makes document-bounded windows with padding excluded from target loss. common.py shares configuration/source checks, token-byte handling and fingerprints. vendor/ contains the licensed Kronecker reference implementation; this is a reference, not a claim that G4 KE2 has arrived. The tokenizer/data are external arguments, not committed assets. Dependencies are in ../requirements.txt.

Example from the lab repository root, using the actual external dataset/tokenizer locations:

```text
python teams/05-architecture/harness/check_config.py teams/05-architecture/configs/tiny_v0.yaml
python teams/05-architecture/harness/train.py --train --device cuda --config teams/05-architecture/configs/tiny_v0.yaml --data-dir DATA_DIRECTORY --tokenizer TOKENIZER_JSON --out OUTPUT_DIRECTORY_A
python teams/05-architecture/harness/train.py --train --device cuda --config teams/05-architecture/configs/tiny_v0.yaml --data-dir DATA_DIRECTORY --tokenizer TOKENIZER_JSON --out OUTPUT_DIRECTORY_B
python teams/05-architecture/harness/compare_runs.py OUTPUT_DIRECTORY_A OUTPUT_DIRECTORY_B
```

The config seed is 1234. Both commands start from a newly initialized model and require new output directories. No optimizer/resume state is shared between runs. Without --train, train.py only inspects the filled config. Optional --device cpu uses the same protocol; the same-seed guarantee is for the same recorded environment, not automatic CPU/GPU equivalence. A DDP branch exists but current V5-control multi-GPU verification is not yet claimed.

## G8 — 27 October / integration on 29 October

Metric names, units, denominators and flush behavior are listed in experiments/plan_v0.md. Agree the concrete logger/alarms API and joint acceptance tests. The current nested log() function in train.py is a local stub boundary for replacement, not the delivered G8 service.

## Git flow

Use a contributor branch in the actual lab checkout. Stage ONLY the intended team files; inspect staged content for generated data, caches, secrets, local paths and unrelated changes. Commit, push the branch, then run the instructor's command:

```text
gh pr create --repo theschoolofai/era-v5-lab --fill
```

Shivanshu reviews. This local candidate has not been copied into the lab checkout, committed, pushed or opened as a PR. Do not claim those steps are complete. Leave TSAI approval and final-size updates visible as pending work.
