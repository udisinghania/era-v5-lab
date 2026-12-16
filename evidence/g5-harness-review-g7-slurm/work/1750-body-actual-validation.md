## Contributor Details

Name: @udisinghania

Team: G5 Architecture

## Problem

After #1694, explicit rollbacks have a unique checkpoint branch. #1744 preserves that selection if the rollback attempt crashes before its first save. However, the source checkpoint predates the rollback: its G5 history has no event for that decision. Ordinary resume can therefore lose the permanent rollback quality exclusion and open an external logger despite the hold.

## Proposed G5 change

- Recover a missing rollback event from the active record in G7's **public restore result**, before finalizing the attempt block or opening writers.
- Keep the rollback decision's source step, path and branch, even when corruption forces a fallback to an older checkpoint. Do not duplicate an event already in committed history.
- Preserve `DRAFT_ROLLBACK_NOT_A_QUALITY_RESULT`, the logger hold, and the event in subsequent native/committed checkpoints and resumes.
- Keep this invocation's reason as `resume`, its own attempt ID, and parent attribution from committed history. A killed attempt is not guessed as its parent.
- Hold with exit 78 if a rollback-named branch lacks matching committed history and the required public record, or the record is invalid. No private G7 state or independent pointer reread is used.

Recovered events omit `tokens`: G7's record does not provide the source token count, and an older fallback checkpoint's count would be wrong. Explicit rollback events retain their existing token field. G5/G8 review is needed for this optional-field boundary; the current adapter consumes the event count and step.

## G7 dependency — keep draft

#1744 is merged. #1755 implements the public restore interface this PR needs: `info["rollback"]` on explicit rollback, ordinary resume and fallback (`None` otherwise), including `source_path`, `from_step` and `branch`. It broadcasts the pointer reading and record for cross-rank consistency. Tested head: `88ca7a3d`; status at validation update: **open, not merged**.

G7 continues to own shared launcher/restore candidate selection, fencing after all ranks restore, pointer persistence, safe fallback and exact branch naming. No G7 implementation is included here. The agreed `rollback-<attempt ID>` naming from #1694 stays unchanged.

## Validation — actual published revisions, 9 December 2026

Isolated combination of main `2d06ead7`, this PR's code `13543c01`, and **actual #1755 head `88ca7a3d`**. No prototype or test-only G7 interface patch was used.

- **74 passed, 2 skipped, 40 warnings, 36 subtests passed in 135.09s (0:02:15)**; no failures. The two skips are CUDA-only.
- All five real-G5 crash/recovery cases pass: ordinary resume, safe corrupted-target fallback, exit 78 with no allowed checkpoint, quality exclusion across subsequent committed/native resumes, and the logger hold before writer opening.
- The run also includes rollback-history helper tests, four existing G5 checkpoint/attempt/rollback files, G7 monitoring tests and G8 adapter tests, including the existing G5/G7/G9/G8 metadata-handoff test.
- Explicit rollback values are unchanged: `completed = info["step"]` and `tokens = info["tokens"]` immediately after restore, before event creation. Existing real AdamW/Muon tests check the event's source path and token count against restored history.

This supersedes the prototype evidence for the joint interface. Historical failure/prototype results remain in the integration note. It does not mean main alone has #1755's interface or establish distributed/production approval.

The new tests hard-terminate a child process after a real G5 update and before its first rollback save. They cover ordinary recovery, corrupted-target fallback, exit 78 with no allowed checkpoint, permanent exclusion, logger refusal before writer opening, and lineage surviving the next committed/native resume. The G8 adapter is checked without lifting the logger hold or using a live service.

Exact setup, original failure evidence and dependency details are in [the integration note](teams/05-architecture/docs/ROLLBACK_RECOVERY_INTEGRATION.md).

## Review and rollout

- **G5:** review recovered lineage, permanent exclusion and the optional source-token field.
- **G7:** review and land #1755; its separate multi-rank tests cover the public-record consistency contract.
- **G8:** confirm recovered-event ingestion; the separate late-eval filtering follow-up remains open.

This changes the trainer source identity. As agreed on #1694, it must land within the before-first-production-checkpoint rollout boundary; no identity bypass is added. Keep draft until the G7 dependency lands and the actual combined changes pass joint validation. The production rollback logger hold remains.

Evidence is one CPU process on Windows with PyTorch 2.14.1+cpu. No GPU, distributed broadcast, world-size-change, S3, real Slurm, live ClickHouse or production acceptance is claimed. #1744 owns the separate reshard naming coverage; local one-process testing does not reproduce G7's distributed coverage.
