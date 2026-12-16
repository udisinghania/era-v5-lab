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

Depends on #1744 **plus an agreed interface addition**: return `info["rollback"]` on ordinary resume and fallback, not only explicit `from_step`. The record must expose `source_path`, `from_step` and `branch` consistently on every rank. Head `8fee2f2a` does not yet return it on those paths.

G7 continues to own shared launcher/restore candidate selection, fencing after all ranks restore, pointer persistence, safe fallback and exact branch naming. No G7 implementation is included here. The agreed `rollback-<attempt ID>` naming from #1694 stays unchanged.

## Validation

- Before the fix, real G5 + #1744: **3 passed, 2 failed**; recovery itself worked, but quality exclusion and the logger hold were lost.
- With this G5 fix + unchanged #1744 head `8fee2f2a`: **5 passed, 4 failed** across the helper and recovery tests. Missing public metadata now causes exit 78; the recovery dependency is intentionally unresolved, not presented as green.
- With this G5 fix + #1744 + an **isolated, uncommitted G7 interface prototype** returning the active record on resume/fallback: **74 passed, 2 skipped, 40 warnings, 36 subtests passed in 219.23s (0:03:39)**. This run includes the new helper/recovery tests, four existing G5 checkpoint/attempt/rollback files, G7 monitoring tests and G8 adapter tests.
- The G7 prototype is not in this PR, not merged, and not an approved distributed contract. Repeat joint validation against the actual G7 revision before marking ready.

The new tests hard-terminate a child process after a real G5 update and before its first rollback save. They cover ordinary recovery, corrupted-target fallback, exit 78 with no allowed checkpoint, permanent exclusion, logger refusal before writer opening, and lineage surviving the next committed/native resume. The G8 adapter is checked without lifting the logger hold or using a live service.

Exact setup, original failure evidence and dependency details are in [the integration note](teams/05-architecture/docs/ROLLBACK_RECOVERY_INTEGRATION.md).

## Review and rollout

- **G5:** review recovered lineage, permanent exclusion and the optional source-token field.
- **G7:** agree/implement the public record on ordinary resume/fallback and validate cross-rank consistency.
- **G8:** confirm recovered-event ingestion; the separate late-eval filtering follow-up remains open.

This changes the trainer source identity. As agreed on #1694, it must land within the before-first-production-checkpoint rollout boundary; no identity bypass is added. Keep draft until the G7 dependency lands and the actual combined changes pass joint validation. The production rollback logger hold remains.

Evidence is one CPU process on Windows with PyTorch 2.14.1+cpu. No GPU, distributed broadcast, world-size-change, S3, real Slurm, live ClickHouse or production acceptance is claimed. #1744 owns the separate reshard naming coverage; a prototype test is not evidence that its interface has landed.
