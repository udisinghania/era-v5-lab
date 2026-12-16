# Unique rollback checkpoint branches: G5 draft proposal

Base: main `5981d93e`. Follow-up to #847, #1479 and merged #1643.
This proposes changing rollback continuation policy and needs G5/G7/G8 review.
It does not activate rollback logging or a production launcher route.

## Problem

G7's epochs already prevent checkpoint overwrites. Two saves at the same step can
live at `main/step_00000600-e2` and `main/step_00000600-e3`. The remaining gap is
identity: both say branch `main`, so a late abandoned eval cannot be distinguished
from a surviving eval by `eval_mini.checkpoint_branch`.

## Proposed behavior

Only an explicit `--resume-committed --from-step N` allocates its invocation UUID
before restore and passes `new_branch="rollback-<UUID>"` to G7's existing restore
API. Rank 0 generates and broadcasts the ID. The same ID is reused in the attempt
block after restore, once its parent and restored step are known. Writer ordering
is unchanged: restore -> finalized attempt block -> G8 writer -> replay/train.

The source selection stays newest committed candidate at exactly N across
branches; explicit failures still refuse without fallback. Its source remains in
`from_path`. The rollback event's `branch` and restore result's `branch` now name
the destination. Subsequent commits put that branch in their paths, manifests and
journal entries. No `--branch` CLI option or source selector is added.

Every explicit rollback invocation gets a distinct destination, even if an earlier
checkpoint restores a shorter rollback_events list. Ordinary fresh/native/resume
paths keep their behavior; a committed resume on a rollback branch stays there
rather than creating another branch. A rollback with no updates still publishes
no duplicate checkpoint; its selected committed path remains the source path.

## Cross-team handoff

G9's existing checkpoint reader obtains the string branch from the actual G7
manifest. G8's eval parser retains it as checkpoint_branch. The rollback prefix
makes the destination traceable to the invocation ID stored in G8 run_attempts.
G8's numeric monitoring branch is a separate identifier; it is not replaced by
the G7 string branch in this PR.

The committed joint test uses the real G5 trainer and G7 filesystem store, G9's
checkpoint metadata reader and G8's adapter, watcher and eval parser (with fake
ClickHouse). It checks two repeated-count rollbacks, distinct branch handoff,
writer/producer IDs and ordinary resume on the destination. Its rollback writer
is enabled only by a test mock suppressing the existing hold errors.

## Remaining work and safety

G8 still needs to use checkpoint_branch in eval-lag filtering. #1643's late-score
strict xfail is not removed or claimed fixed here. Distinct metadata is necessary
but does not by itself fix the alarm. G5/G7/G8 must agree this change from #847's
restored-branch continuation policy and validate the consumer before enabling it.

Fencing/epochs, old checkpoint files, model/optimizer/RNG/sampler restore, permanent
rollback quality exclusion, strict identity and the production logger hold remain.
The trainer source hash changes; there is no bypass for older production
checkpoints. A reviewed rollout boundary is required. No GPU/NCCL, S3, real Slurm,
live ClickHouse or quality/production approval is claimed.
