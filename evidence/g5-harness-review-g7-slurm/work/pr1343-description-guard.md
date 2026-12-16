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
- An initialized non-Gloo backend raises a clear `CheckpointError` before store
  access or collectives. This revision supports Gloo only.
- The previous-attempt-stopped requirement remains with the launcher/caller.

## Tests
Rebased onto main `75275282`; revision `5db3c1ec`. PyTorch 2.14.1+cpu.
- Focused precommit/checkpoint/watchdog/rollback regression: **29 passed,
  2 CUDA-only skips, 45 subtests passed**.
- Two real CPU Gloo processes cover step-zero commit and six refusal/error
  scenarios before and after claim. Nonzero-rank candidate reads are forbidden;
  a collective after refusal checks that both ranks leave startup together.
- Backend guard tests cover NCCL, MPI and UCC rejection before candidate reads,
  claim or broadcasts. Single-process ordering and fencing/race tests remain.
- `git diff --check` passed.

## Review boundary
G5 has signed off on the startup contract. This rebased Gloo-only revision is
ready for review per TSAI's latest request; G7 sign-off remains pending. It does not enable
multi-GPU G5 training or change #1272, the production launcher, D4, checkpoint
formats or G7 claim internals. It does not coordinate rank loss or exceptions
inside G7's collective claim. CPU Gloo results are not NCCL, multi-GPU, S3 or
target-cluster acceptance. Those remain separate validation requirements.

Follow-up to #826; tracks the multi-rank item in #819 D3/C12.
