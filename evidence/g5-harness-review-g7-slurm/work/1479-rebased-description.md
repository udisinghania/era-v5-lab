## Contributor Details
Name: Udit Singhania (@udisinghania)
Team: G5 Architecture

## Problem and behavior
A run ID or output folder cannot identify which attempt produced replayed metrics.
This PR gives each trainer invocation a UUID and preserves the producer of each
metrics row across fresh starts, checkpoint resumes and rollbacks.

After restore completes, the trainer writes the finalized attempt block to
`manifest.json`, then opens the G8 writer, then replays history and trains:

```json
{"attempt": {"id": "<UUID4 hex>", "parent_id": "<producer ID or null>", "reason": "resume", "start_step": 500}}
```

- A new invocation gets a new ID, independent of Slurm and training RNG. With an
  initialized process group, rank 0 generates and broadcasts it.
- New metrics rows receive `attempt_id` before entering checkpoint history.
  Restored rows retain their original IDs; legacy rows are not relabelled.
- `parent_id` is the last restored row's producer. With no rows, the saved
  checkpoint attempt supplies the step-zero fallback. Unknown parents stay null.
- `reason` is `fresh`, `resume` or explicit-step `rollback`. Opt-in growth/puzzle
  initializers keep IDs and lineage but omit only reason. No stage label or
  fallback resume is invented; later ordinary resumes record resume normally.
- The attempt block is also persisted in native checkpoints and G7 loader history.

G8's merged #1480 maps the manifest ID to `written_by`, preserves row `attempt_id`,
and emits parent/reason/start-step fields. An absent initializer reason stays
absent on G8 lines and is stored as empty by its watcher.

## Agreement and review status
G5's initializer correction is implemented. G8 confirmed the field set and missing
reason on #1479. G7's lead confirmation is reproduced in the thread: optional
history is stored/checksummed/returned unchanged, no G7 schema change is needed,
the step-zero fallback is supported, and rank-consistent IDs must be preserved.

The cross-team contract is agreed. This PR is ready for code review; it is not
merge, logger activation or deployment approval.

## Validation against current main
Rebased onto main **`5039f123`**, including merged #1480 (`20f47d42`). No rebase
conflicts; the final local tree was checked against the tested isolated checkout.
PyTorch **2.14.1+cpu**:

- G5 attempt, precommit, checkpoint/restore, watchdog and rollback tests, G8 adapter
  tests, and both G7 T33 cases: **72 passed, 2 CUDA-only skips, 45 subtests passed**.
- Linux G8 watcher, eval-lag and private-panel tests: **86 passed, 5 skipped**.
- The real-trainer/G8 initializer test is committed. It checks writer ordering,
  producer IDs, parent/start-step fields, missing reason, watcher persistence with
  fake ClickHouse, and a later ordinary resume. It injects initializer metadata
  policy rather than constructing a full scientific growth/puzzle initializer.
- Rollback adapter testing suppresses the two existing logger holds in a test
  mock only. The initializer test needs no such bypass.
- `git diff --check` and PR hygiene checks passed.

These are selected regression checks, not a full-suite or live-cluster acceptance
run. Earlier validation is recorded in `ATTEMPT_LINEAGE_PROPOSAL.md`.

## Unchanged boundaries and follow-ups
The production rollback `--logger-factory` hold stays. Lifting it requires a
separate reviewed change after the required monitoring/operational validation.
Checkpoint selection, fencing, training math, sampler/RNG restore and permanent
rollback quality exclusion are unchanged.

Strict source identity remains: adding trainer files changes the source hash,
so older production checkpoints are not automatically accepted across this change.
No bypass is added. No GPU/NCCL, S3 or live ClickHouse acceptance is claimed.

Follow-ups recorded from G7's confirmation:
- G8/G7 joint kill test: an attempt killed before its first commit may have stream
  rows but must not become the next attempt's parent. Parentage follows committed
  history; unreferenced streamed IDs are valid. #1473 is the proposed kill harness.
- Non-blocking: estimate final history-row count and serialized payload size against
  the agreed main-run plan, accounting for per-rank writes at each checkpoint.

This PR does not enable distributed G5 training or change main-run go/no-go.
