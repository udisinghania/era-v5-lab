## Contributor Details
Name: Udit Singhania (@udisinghania)
Team: G5 Architecture

## Problem
Fresh starts, crash resumes and rollbacks need explicit attempt identity for
monitoring. A run ID and a new output folder do not identify which attempt
produced replayed metrics, particularly on hosts without Slurm job IDs.

This is the G5 proposal requested by Team 8 following #847 / #819 C13. It applies
to all trainer attempts, not only rollbacks. It remains a draft for G5/G7/G8 agreement.

## Behavior
After restoring state and before opening metrics writers or training, the trainer
writes an `attempt` block in its output `manifest.json`:

```json
{"attempt": {"id": "<UUID4 hex>", "parent_id": "<producer ID or null>", "reason": "resume", "start_step": 500}}
```

- Each invocation gets a new UUID4 independent of run ID, output path and Slurm.
  It does not consume training RNG. With an initialized process group, rank 0
  generates and broadcasts the ID; this does not establish distributed training support.
- `reason` is `fresh`, `resume` or explicit-step `rollback`; `start_step` is 0 or
  the restored checkpoint step. Ordinary resumes of rollback lineage say `resume`
  while retaining rollback provenance and permanent quality exclusion.
- New metrics rows, including initial step-zero evaluation, receive `attempt_id`
  before being appended to history. Restored rows retain their producer IDs.
- `parent_id` comes from the last restored row. If there are no rows, checkpoint
  `attempt.id` supplies the step-zero fallback. A legacy row without an ID leaves
  the parent unknown (null); history is never backfilled with guessed IDs.
- Native checkpoints and G7 loader history also persist the attempt block. A
  restore with no further training has a new invocation ID but does not take
  ownership of historical rows.

The initial setup manifest is written before committed restore; its attempt block
is finalized only after successful restore. Earlier failures may leave a manifest
without attempt metadata. Native growth/puzzle initializers currently follow the
restored-state `resume` path; this is included in the interface questions below.

## Scope and safety
The external-logger hold stays in place. No G8 adapter, G7 store implementation,
checkpoint pointer format or launcher route is changed. Training math, checkpoint
selection, sampler/RNG restore, fencing and quality-exclusion policy remain intact.

G5's loader adapter accepts additional history fields; G7 stores/checksums that
payload. Local tests exercise the real filesystem store, but G7 confirmation of
the metadata contract is still requested.

Legacy metadata format remains readable. Strict source/config/artifact/data/device/
software identity checks are unchanged: adding this code changes source hashes,
so older production checkpoints are not automatically accepted across this change.
No identity bypass or production rollout is proposed here.

## Validation
Base `74ed0638`; PyTorch 2.14.1+cpu:

- **6 new tests passed**: UUID/RNG behavior, parent selection, rank-1 UUID broadcast
  path (mocked), and real native/G7 fixtures for fresh start, committed/native resume,
  rollback, no-update resume, legacy history and step-zero history without rows.
- Full G5 suite, G8 adapter and both G7 T33 cases: **777 passed, 21 skipped,
  202 subtests passed; 4 failures** in unrelated optimizer-pin hash checks.
- Those same four failures reproduced on untouched main. Windows CRLF conversion
  changed the pinned bytes. All **4 passed separately** using an exact Git-blob/LF
  copy via the existing source override. Pinned files and checks were not modified.
  This is split-run evidence, not a single green full-suite run.
- Restored producer IDs and real checkpoint-history persistence are checked;
  rollback traces/model tensors match ordinary continuation.
- `git diff --check` passed.

No joint test with Team 8's pending implementation, GPU/NCCL, S3 or target-cluster
acceptance is claimed.

## Requested agreement before ready for review
- **G5 / Shivanshu:** trainer behavior, restored-initializer reason and the strict
  source-identity rollout boundary.
- **G7 / Suresh:** support for optional attempt metadata in checkpoint history and
  the step-zero fallback; any extra store/restore validation needed.
- **G8 / Nikhil:** field names, null-parent fallback and replayed-row attribution.
  G8 must preserve each row's `attempt_id`, rather than assigning the current
  manifest ID to replayed rows.

Keep this draft pending interface agreement. Lifting the external-logger hold
requires a separate reviewed change after G8 integration and joint validation.
