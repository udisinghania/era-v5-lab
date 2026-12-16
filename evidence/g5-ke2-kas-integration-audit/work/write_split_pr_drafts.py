from pathlib import Path

output = Path(__file__).parents[1]/'outputs'
g5 = '''Branch: G5-kas-validation
Commit: G5: validate KAS CUDA/bf16 and fix hidden-vector tooling
PR title: G5: validate KAS CUDA/bf16 and fix hidden-vector tooling

PR description:

Follow-up to merged #765/#717. Adds bounded CUDA/bf16 validation and fixes the
hidden-vector CLI's p1536 loading and codec metadata. Only G5 files change.

### Changes

- Add public-fixture CUDA parity, bf16 precision and accumulated optimizer/RNG
  continuation tests.
- Add a three-step validation arm retaining dryrun2's T2 weights and full p1536
  vocabulary, with context 32 and batch 2/microbatch 1.
- Exercise Team 10's adapters with the actual KAS model and check the public
  affine head-fold equation.
- Select hidden-vector tokenizer identity from the saved manifest, report the
  actual 2048-wide codec and identify KAS head inputs. Retain the legacy top1 field.
- Record tested scope and dependencies in
  teams/05-architecture/jobs/evidence/2026-11-24-kas-cuda/validation.json.

### Validation

- After separating the G7 changes, all 14 focused G5 tests passed on this branch.
- Four focused CUDA/config checks passed on RTX 3070 Laptop GPU, PyTorch 2.5.1+cu124.
- The uninterrupted 176398881-parameter T2 bf16 training smoke passed.
- With the separate G7 metadata fix applied, all 282 G5 tests passed and the
  committed step-zero/stop/resume smoke reproduced model, optimizer, stream,
  loss trace and all CPU/CUDA/Python/NumPy RNG states bit for bit.
- Team 7 safetensors exchange strictly reloaded the resulting checkpoint with
  an identical model hash. Its CPU probe was not compared against CUDA-only probe bits.
- The resumed real T2 checkpoint produced eight 512-wide hidden vectors on CUDA.
- Relevant evaluation/watcher/logging checks: 115 passed, 3 skipped. Core
  post-training adapter checks: 19 passed, 1 skipped, 3 deselected.
- git diff --check passes.

### Separate checkpoint fix and remaining scope

The Windows CUDA/NCCL checkpoint metadata fix is deliberately separate on
G7-cuda-checkpoint-fix. Link that PR here once opened. It is required for Windows
CUDA committed checkpoint creation/resume; the independent KAS tests and
uninterrupted training do not require it. The combined full-suite/checkpoint
results above are not a standalone Windows checkpoint pass without it.

This is synthetic mechanics validation at reduced context/batch, not a quality
result or full Dry Run 2. Remaining: production-shape/staged-data validation,
full Team 9 watcher/benchmark scoring on its supported runtime, and Team 12's
KAS-aware folded HF exporter (the current converter rejects KAS keys).

KAS equations, optimizer settings and training recipe are unchanged. TST and
optional head SGD stay off; numeric cache support is not expanded. No G7 source
changes, generated caches, large weights or private reference source are included.
'''
g7 = '''Branch: G7-cuda-checkpoint-fix
Commit: G7: guard NCCL metadata on CUDA-only builds
PR title: G7: handle CUDA builds without NCCL in checkpoint metadata

PR description:

Windows CUDA builds can run training without NCCL. env_manifest() currently
queries torch.cuda.nccl.version() whenever CUDA is available, raising
AttributeError: torch._C has no attribute _nccl_version and preventing a
single-process step-zero checkpoint.

### Changes

- Query the NCCL version only when CUDA and the distributed NCCL backend are
  available; otherwise record the existing "none" value.
- Preserve version reporting for NCCL-enabled builds.
- Add regression cases for CUDA without NCCL, NCCL present and CPU-only execution.

Only teams/07-infrastructure/ckpt/ckpt.py and its test_provenance.py change.
Team 7 review requested. No model, optimizer, checkpoint layout or training
recipe changes are included.

### Validation

- The three new regression tests passed on this branch; git diff --check passes.
- Combined validation with the separate G5 changes passed 12 provenance checks
  and all 282 G5 tests.
- With this guard applied, the real 176398881-parameter T2 CUDA/bf16 smoke saved
  step zero, stopped after step 1 and resumed to step 3 with bit-identical weights,
  optimizer, stream, loss trace and all CPU/CUDA/Python/NumPy RNG states.
- The legacy restore-job entry point remains unqualified locally: it requires
  torch >=2.14.1, while the G5 validation runtime is the pinned 2.5.1+cu124 build.

The companion G5 validation PR will be linked once opened. This PR supplies its
Windows CUDA committed-checkpoint prerequisite; the KAS forward/backward tests
and uninterrupted training work independently.
'''
(output/'kas-validation-pr-draft.txt').write_text(g5,encoding='utf8')
(output/'g7-cuda-checkpoint-pr-draft.txt').write_text(g7,encoding='utf8')
print('Updated both PR drafts.')
