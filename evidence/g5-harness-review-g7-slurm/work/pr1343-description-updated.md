## Contributor Details
Name: Udit Singhania (@udisinghania)
Team: G5 Architecture

## Why
#826 left a multi-rank startup prerequisite: each rank read candidates independently.
If one rank sees a commit or a read error while another sees an empty store, one
can exit while another enters collective claim or step-zero saving and waits.
This is the G5 follow-up requested under D3/C12 in #819.

## What changes
- Rank 0 classifies candidates before and after claim, and broadcasts the decision
  or candidate-read error to every rank.
- Every rank still calls G7's public collective claim. Candidate refusal before
  claim leaves ownership unchanged; the second check still detects a racing commit.
- Single-process startup retains candidates -> claim -> candidates behavior.
- The previous-attempt-stopped requirement remains with the launcher/caller.

## Tests
Base: main `339f629f`. PyTorch 2.14.1+cpu.
- Focused precommit/checkpoint/watchdog/rollback regression: **28 passed,
  2 skipped, 42 subtests passed**. The two skips are CUDA-only cases.
- Final single-process precommit recheck: **8 passed, 2 subtests passed**.
- `git diff --check` passed.
Two actual CPU Gloo processes exercise step-zero commit and six refusal/error
scenarios across both checks. Nonzero-rank candidate reads are forbidden, and a
collective after each expected error verifies both ranks exited startup together.
Existing fencing, race, checkpoint, watchdog and rollback checks are also run.

## Review boundary
This PR is ready for G5/G7 review of startup coordination; approval is pending. It does not enable
multi-GPU G5 training or change #1272, the production launcher, D4, checkpoint
formats or G7 claim internals. It does not coordinate rank loss or exceptions
inside G7's collective claim. CPU Gloo results are not NCCL, multi-GPU, S3 or
target-cluster acceptance. Those remain separate validation requirements.

Follow-up to #826; tracks the multi-rank item in #819 D3/C12.
