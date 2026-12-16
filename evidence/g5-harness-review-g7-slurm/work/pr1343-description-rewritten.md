## Contributor Details
Name: Udit Singhania (@udisinghania)
Team: G5 Architecture

## Problem
#826 added recovery for a run that was claimed but has no committed checkpoint.
Its startup helper checked checkpoint candidates independently on every rank.
If ranks saw different store contents, or one rank hit a read error, one could
stop while another entered a collective claim or step-zero save and waited.

This PR addresses the G5 multi-rank startup follow-up requested in #819 D3/C12.

## Behavior after this change
For an initialized **Gloo** process group:
1. Rank 0 checks for committed checkpoint candidates and broadcasts its decision
   or read error to all ranks.
2. If candidates exist or the read fails, every rank raises `CheckpointError`.
   This first check happens before claiming, so a refusal leaves ownership unchanged.
3. Otherwise, every rank calls G7's existing collective `claim()`.
4. Rank 0 checks candidates again and broadcasts the result. A checkpoint found
   during this second check makes every rank refuse startup and request committed
   resume; a read error also stops every rank.
5. If both checks succeed, startup returns the claimed epoch and the trainer can
   proceed to its existing step-zero commit.

Nonzero ranks do not read candidates. Without an initialized process group, the
existing `candidates()` -> `claim()` -> `candidates()` behavior is retained.

An initialized **non-Gloo backend, including NCCL, is rejected** with a clear
`CheckpointError` before candidate reads, claim or broadcasts. This makes the
implementation's supported backend match the available test evidence.

## Changes in this PR
- `harness/week2/precommit.py`: rank-0 classification, decision/error broadcasts,
  and the Gloo-only backend guard.
- Distributed test worker and precommit tests: coordinated success/refusal/error
  cases, and rejection of unsupported backends before store access or collectives.
- D3 documentation: supported behavior, validation and remaining boundaries.

## Validation
Revision `5db3c1ec`, rebased onto main `75275282`, using PyTorch **2.14.1+cpu**:

- Focused D3 precommit, checkpoint, watchdog and D4 rollback regressions:
  **29 passed, 2 CUDA-only skips, 45 subtests passed**.
- Two real CPU Gloo processes cover successful step-zero commit and six refusal
  or read-error scenarios across the pre-claim and post-claim checks.
- The tests forbid candidate reads on nonzero ranks, check matching errors and
  ownership state, and run a collective after refusal to detect divergent exits.
- Backend guard tests reject NCCL, MPI and UCC before candidate reads, claim or
  broadcasts. Existing single-process, fencing and racing-commit tests remain active.
- `git diff --check` passed.

These results validate CPU Gloo startup coordination. NCCL, multi-GPU training,
S3 and target-cluster acceptance have not been validated by this PR.

## Review and remaining work
G5 signed off on the startup contract before this guard revision. TSAI requested
the non-Gloo guard, rebase and return to ready for review; those changes are now
included. G7 sign-off and review of this revision remain pending.

The launcher/caller must still establish that the previous attempt stopped.
G7's claim implementation, checkpoint formats and launcher routing are unchanged.
Rank loss and exceptions inside G7's collective claim remain outside this change.

This PR does not establish distributed G5 training readiness or authorize a main
run. #1272's one-GPU launcher scope and D4 rollback work remain separate.
