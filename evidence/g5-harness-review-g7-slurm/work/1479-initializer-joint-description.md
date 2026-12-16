## Contributor Details

Name: Udit Singhania (@udisinghania)

Team: G5 Architecture



## Problem

Fresh starts, crash resumes and rollbacks need explicit attempt identity for monitoring. A run ID and a new output folder do not identify which attempt produced replayed metrics, particularly on hosts without Slurm job IDs.



This is the G5 proposal requested by Team 8 following #847 / #819 C13. It applies to all trainer attempts, not only rollbacks. It remains a draft for G5/G7/G8 agreement.



## Behavior

After restoring state and before opening metrics writers or training, the trainer writes an `attempt` block in its output `manifest.json`:



```json

{"attempt": {"id": "<UUID4 hex>", "parent_id": "<producer ID or null>", "reason": "resume", "start_step": 500}}

```



- Each invocation gets a new UUID4 independent of run ID, output path and Slurm. It does not consume training RNG. With an initialized process group, rank 0 generates and broadcasts the ID; this does not establish distributed training support.

- `reason` is `fresh`, `resume` or explicit-step `rollback`; `start_step` is 0 or the restored checkpoint step. Ordinary resumes of rollback lineage say `resume` while retaining rollback provenance and permanent quality exclusion.

- New metrics rows, including initial step-zero evaluation, receive `attempt_id` before being appended to history. Restored rows retain their producer IDs.

- `parent_id` comes from the last restored row. If there are no rows, checkpoint `attempt.id` supplies the step-zero fallback. A legacy row without an ID leaves the parent unknown (null); history is never backfilled with guessed IDs.

- Native checkpoints and G7 loader history also persist the attempt block. A restore with no further training has a new invocation ID but does not take ownership of historical rows.



The initial setup manifest is written before committed restore; its attempt block is finalized only after successful restore. Earlier failures may leave a manifest without attempt metadata. Opt-in growth/puzzle initializers retain IDs and lineage but omit only the

`reason` key, per G5 review. No null, guessed resume or new label is emitted.



## Scope and safety

The external-logger hold stays in place. No G8 adapter, G7 store implementation, checkpoint pointer format or launcher route is changed. Training math, checkpoint selection, sampler/RNG restore, fencing and quality-exclusion policy remain intact.



G5's loader adapter accepts additional history fields; G7 stores/checksums that payload. Local tests exercise the real filesystem store, but G7 confirmation of the metadata contract is still requested.



Legacy metadata format remains readable. Strict source/config/artifact/data/device/ software identity checks are unchanged: adding this code changes source hashes, so older production checkpoints are not automatically accepted across this change. No identity bypass or production rollout is proposed here.



## Validation
Current revision `bd107445`, based on `74ed0638`, PyTorch 2.14.1+cpu:

- Combined with G8 #1480 `d852a3c7`: G5 attempt, G8 adapter and G5 rollback
  tests: **42 passed, 2 CUDA-only skips, 14 subtests passed**.
- Initializer metadata tests retain IDs/lineage in manifest, native checkpoint
  and real G7 loader history while omitting reason. A subsequent ordinary resume
  preserves the parent/row IDs and records `resume` normally. The metadata fixture
  does not construct a full scientific growth/puzzle initializer.
- A reproducible joint test runs the actual trainer and G8 writer for fresh,
  committed resume, explicit rollback and native resume. It checks writer ordering,
  unchanged replayed producer IDs and invocation metadata. It skips explicitly
  when the G8 lineage adapter is absent.
- Rollback logging is enabled only by a test mock suppressing the two existing
  hold errors. Production guards are unchanged. G8 initializer acceptance is now covered against third commit `5ed623b8`;
  see the additional validation below.
- `git diff --check` and PR hygiene checks passed.

Earlier full-suite evidence for `4f283d57` (not rerun as a full suite for this revision):
777 passed, 21 skipped, 202 subtests passed, with four unrelated optimizer-pin
hash failures also reproduced on untouched main. Those four passed separately
using exact Git-blob/LF pin bytes. This remains split-run evidence.

No live ClickHouse, GPU/NCCL, S3, complete alarm/branch semantics or target-cluster
acceptance is claimed by the joint metadata test.

## Requested agreement before ready for review

- **G5 / @shivman :** trainer behavior, restored-initializer reason, and the strict source-identity rollout boundary.

- **G7 / @sureshmantha :** support for optional attempt metadata in checkpoint history and the step-zero fallback; any extra store/restore validation needed.

- **G8 / @nikshrimali :** field names, null-parent fallback and replayed-row attribution. G8 must accept an absent `reason` on initializer attempts without inventing a
  value, and preserve each row's `attempt_id`, rather than assigning the current manifest ID to replayed rows.



Keep this draft pending interface agreement. Lifting the external-logger hold requires a separate reviewed change after G8 integration and joint validation.



## Third-commit G8 agreement and committed initializer test
G8 confirmed the field contract and absent initializer reason in
[#1479 discussion](https://github.com/theschoolofai/era-v5-lab/pull/1479#issuecomment-7441003504).

Revision `94d5856b` adds the reproducible
`test_initializer_with_g8_missing_reason_adapter_and_watcher` regression to the
G5 test file. With G8 #1480 `5ed623b8`: **41 tests passed, zero failures** on
PyTorch 2.14.1+cpu (G5 attempt tests plus G8 adapter tests).

The real trainer and writer preserve producer IDs and current-invocation metadata;
initializer reason is absent from G8 lines and empty in the watcher's attempt
record. The test also checks writer ordering, preserved replay IDs and a subsequent
ordinary resume's parent. It uses G8's fake ClickHouse, injects initializer metadata
policy rather than building a scientific initializer, and needs no rollback-hold
suppression. It skips explicitly when the G8 lineage adapter is unavailable.

Only tests and documentation changed in this revision. Production code, strict
source identity and the rollback logger hold are unchanged. This evidence is not
live-ClickHouse, GPU or deployment approval. The PR remains draft pending G7's
checkpoint-history confirmation and final review.
