## Contributor Details
Name: @udisinghania
Team: G5 Architecture

## Problem
After an explicit rollback, the trainer currently continues on the restored checkpoint's branch. Old and retrained checkpoints therefore both report `main`. G7 epochs already prevent file overwrites, but the shared branch identity prevents G8 from reliably distinguishing a late abandoned eval score. This is the G5 follow-up requested in #1643, not the complete G8 alarm fix.

## Proposed change
Only for `--resume-committed --from-step N`:

- Generate/broadcast the invocation UUID before calling G7 restore.
- Pass `new_branch="rollback-<UUID>"` through G7's existing public API.
- Reuse that exact UUID in the finalized attempt block after restore, so the branch can be correlated with G8's attempt lineage.

The finalized metadata/writer order remains restore -> attempt block -> G8 writer -> replay/train. New commits carry the destination branch in their path, manifest and journal; rollback provenance retains its source in `from_path` and records the destination in `branch`.

Repeated rollbacks get different destination names even if an earlier checkpoint restores a shorter rollback_events list. Ordinary same-world committed resumes stay on their restored branch; G7's existing reshard branch policy is unchanged. Source selection is still the newest candidate at exactly N across branches, and explicit selection never falls back. Zero-update restores still publish no copy. No new `--branch` CLI option, source selector or G7/G8 production edit is added.

## Cross-team evidence
The joint test uses the actual G5 trainer and G7 filesystem checkpoint store, G9's checkpoint metadata reader, and G8's adapter/watcher/eval parser with fake ClickHouse. It checks:

- two rollbacks to older checkpoints whose event counts repeat;
- unique destination branches and reuse of the invocation UUID;
- ordinary resume retaining the destination;
- preserved producer IDs and distinct G8 monitoring branches;
- the same step on main and two rollback branches surviving as distinct `checkpoint_branch` values in G8's parsed eval rows.

The test checks metadata handoff, not scientific eval scoring or a live server. Rollback logging is enabled only by the existing test-only hold suppression.

## Validation

Base `5981d93e`; PyTorch 2.14.1+cpu. The real G5/G7/G9/G8 metadata-handoff test passes. All G5 tests passed in the broader run.

The broader G7/G8 checks were not fully green: failures included a Windows signal limitation, platform/path fixtures and an existing Team 2 fixture failure. Exact counts, reproductions and limitations are recorded in [the proposal document](teams/05-architecture/docs/ROLLBACK_BRANCH_IDENTITY_PROPOSAL.md).

G8's late-abandoned-score xfail remains pending its eval-lag filter change. The full G7 distributed/backend matrix, GPU execution and live services were not exercised. These results do not establish production acceptance.

## Review and rollout boundary
This proposes changing #847's restored-branch continuation policy. Please review that contract across G5, G7 and G8 before taking this draft ready.

G8 must still consume `checkpoint_branch` in the eval-lag filter. #1643's strict late-abandoned-score xfail remains in place; this PR neither changes G8's filter nor claims that the alarm is fixed. G8's numeric monitoring branch and G7's string checkpoint branch remain separate identifiers linked through the attempt UUID.

Pending review and follow-up:

- **G5:** review the rollback continuation behavior and source-hash rollout boundary.
- **G7:** confirm the existing `new_branch` restore interface and subsequent resume behavior; no G7 production-code change is proposed here.
- **G8:** consume `checkpoint_branch` in eval-lag filtering and close #1643's late-abandoned-score xfail.
- **G9:** confirm branch propagation through the eval watcher; local coverage exercises its checkpoint metadata reader, not live model evaluation.

The production rollback logger hold and launcher routing are unchanged. So are fencing/epochs, checkpoint integrity, model/optimizer/RNG/sampler restoration, permanent rollback quality exclusion and strict source identity. Old checkpoint files remain intact. Trainer source hashes change; no compatibility bypass is added, and the production rollout boundary requires lead/TSAI agreement.

No GPU/NCCL, S3, live ClickHouse, real Slurm or deployment acceptance is claimed.
