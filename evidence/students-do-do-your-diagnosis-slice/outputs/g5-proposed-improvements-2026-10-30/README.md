# Proposed G5 improvements — discussion only

Prepared 30 October 2026. No implementation or group repository changes are included here. This proposal refers to the inspected lab main snapshot de2914755709abcd685fab28aab029ae0a07cfc7; recheck main before implementing.

## Proposed first PR

Title: Harden the existing G5 validator and smoke-test handover

Preserve the group's settings/overrides YAML format, architecture, objective, fixture, existing metric meanings and current CLI. Do not replace the official submission with the larger research bundle.

### 1. Validator and negative tests — highest priority

Files: harness/check_config.py; tests/test_check_config.py.

- Validate record structure before indexing or merging. Report readable errors for malformed YAML, non-mapping records, missing keys and invalid metadata.
- Detect duplicate setting keys before merge collapses them. Reject duplicate override entries too. Detect repeated YAML mapping keys rather than silently accepting the last value.
- Reject unknown setting names, with one explicit allowlist covering BOTH existing base keys and legitimate tiny-only fields. Existing tiny-only settings must remain valid; do not simply reject everything absent from the base.
- Validate positive integer dimensions, expert counts, sequence/batch sizes and step counts; reject booleans used as integers. Validate finite numeric learning rate and clip values and supported precision/optimizer choices.
- Retain divisibility and top-k checks and make invalid zero/negative/type cases fail explicitly.
- Preserve sourced open production fields and zero-flag handover behavior. Print which fields remain pending; distinguish config-contract success from executable-model success. Optionally add a strict executable check without breaking --tiny.
- Retain structured source metadata. Do not migrate to inline comments merely for formatting preference.

Acceptance: current base and tiny return 0 errors; duplicate seed, zero heads, string gradient clip, unsupported optimizer and unknown override each return nonzero. Missing source/value and malformed-input tests also fail cleanly.

### 2. Reproducibility and numerical health

Files: harness/train.py; harness/verify_runs.py; tests/test_smoke_verification.py.

- Set deterministic algorithm controls before execution and configure CUBLAS before CUDA initialization. Seed every RNG actually used. Report unsupported deterministic operations rather than silently relaxing the gate.
- Preserve the current synthetic fixture and training objective. Do not introduce a new architecture, optimizer or objective in this PR.
- Fail clearly on nonfinite losses, gradients and updated parameters. Validate the objective actually differentiated, not only its NTP component.
- Keep losses.txt compatible; add a full-precision or hexadecimal numerical companion because eight-decimal equality is a weaker claim than underlying equality.
- Record resolved config, code revision/dirty status where available, package/device versions and final model identity. Timing and memory observations are not deterministic comparison fields.
- Verify repeated seed traces, finite values and first-to-last loss reduction. Report per-step increases separately. Do not force monotonic losses by smoothing, selecting steps, changing batches or hiding increases.

Acceptance: two independent runs match numerical traces and final model state under the same environment. A deliberately different seed is a negative control. Preserve the distinction between fixture repeatability and real-data learning.

### 3. G8 metric compatibility

Files: harness/metrics_contract_g8.md; minimal changes to harness/train.py.

- Preserve loss = loss_ntp for current consumers. Add loss_total explicitly for the optimized NTP+MTP objective; document the current equal weighting.
- Preserve existing gpu_alloc_gb GiB semantics for compatibility and document the misleading historical suffix. Agree a correctly named canonical field with G8 before deprecating anything.
- Specify zero-based step indexing, loss reduction, token counts, throughput scope, memory units, finite-value policy and flush/close behavior.
- Add simple measured gradient norm and clipping flag only with defined timing: pre-clip norm versus post-clip norm. Avoid unsupported alarm thresholds.
- Flush at the agreed ten-step cadence and on close. Do not claim external G8 logger integration until the actual writer is exercised.
- Include a small sample metric stream. XAI, SAE and PPL/BPB are not needed to land this compatibility fix.

Acceptance: existing metric values retain their meaning; G8 can parse the documented sample. Writer integration remains explicitly pending if its implementation is unavailable.

### 4. Installation and evidence

Files: harness/requirements.txt; README.md; results/verification/*.

- Document a tested Kronecker dependency version/commit and installation procedure. The current missing-package failure must be reproducible and resolved without borrowing a hidden local vendor directory.
- Provide the existing base-check, --tiny check, training and comparison commands from repository root.
- Record exact commands, outputs and environment from the candidate revision; separate previous evidence from newly executed checks.
- Keep machine-readable manifests below a topic subfolder. No tokenizer over 5 MiB, archive, model checkpoint or dataset binary in the PR.

Acceptance: a teammate follows the documented setup and runs the CPU smoke test without personal paths. All changed files pass the repository PR guard.

## Small follow-up: experiment plan

File: experiments/plan_v0.md.

Retain smoke gates as verification, but add a short research plan with one-variable comparisons, fixed token budgets/holdout, metric names, numeric pass bars and explicitly provisional GPU-hour estimates. Prioritise KE compatibility, routing balance, optimizer grouping, GQA/context, and reversible versus ordinary/checkpointed execution. Request TSAI approval; do not imply approval exists. Do not import the entire 42-arm backlog.

## Separate research proposal — not part of the first PR

Only after the team agrees the scope:

1. Real Brahmic tokenizer artifact pin and special-token mapping agreed with G3/G10.
2. G4 raw codec width versus projected model width, matching normalization and output/gradient reference tests.
3. G6 shared model/config bridge and reviewed midpoint integration; forward, backward, inverse/replay and controller-update accounting tests before enabling it.
4. Real-data input, fixed holdout PPL/BPB, deterministic checkpoint/resume and optional RNG-isolated diagnostics from our larger suite.

Decide a single official entry point or clearly labelled experimental path. Do not introduce a second competing canonical train.py. Do not advertise ZeRO-3, EP, reversible training or production-scale transfer as implemented because their config fields exist.

## What I would not change in the first PR

- Config format or whole-suite replacement.
- Tokenizer IDs, KE mathematics, MTP objective or optimizer ownership without agreement.
- New MLA/differential attention/latent MoE/SAE/controller mechanisms.
- Published G8 aliases or units silently.
- G6/G7/G8-owned files without coordinating with those owners.

## Human review before proposing the PR

Reproduce two failing validator cases personally. Explain the bug and the proposed check in your own words. Review every changed line and understand each test. Share the bounded proposal with the lead, then submit for review without merging or replacing the group's submission unilaterally. AI-generated code and passing tests are inputs to review, not independent proof of correctness.

Suggested implementation order: validator/tests -> deterministic numerical checks -> dependency instructions -> G8 contract -> fresh evidence. Stop after this coherent increment rather than expanding scope before the gate.
