# D3: interrupted initialization recovery (draft)

This revises #826 for the simpler direction discussed with Shivanshu and Max.
It remains a draft, not approval to deploy. D4 rollback is separate. Do not
change the running Dry Run 2 trainer, inputs or launch policy for this proposal.

## Problem and resulting behavior

A trainer can claim a run ID and then stop before its first checkpoint commits.
Normal fresh mode correctly refuses the existing claim, while committed resume
has nothing to restore. D3 adds an explicit way to initialize that same logical
run again, after the operator or launcher has confirmed the old attempt stopped.
It does not recover work that was never committed or diagnose why training failed.

`--recover-precommit` is mutually exclusive with native and committed resume.
It requires the checkpoint store, same run ID and same resolved training identity.
Use a fresh output directory. The flag authorizes takeover; it does not prove the
previous process is dead. Claim age and an empty history are not evidence of death.
If the previous attempt cannot be confirmed stopped, retain the exit-78 hold.

## Proposed public G7 interface

This draft proposes `Checkpointer.claim_initial(identity_sha256,
allow_takeover=False)` in G7. Max/G7 still needs to review and agree that API.
G5 calls this method only when `--recover-precommit` is explicit. The method
rejects calls without takeover authorization and cannot create a missing claim.
G5 calls it through a small adapter; G5 no longer writes G7's private `epoch`
or `_ptr_ver` fields, creates lock protocol markers, or holds a lifetime OS lock.
G7's existing short-lived storage CAS lock and checkpoint fencing are unchanged.

The method supports a single-process trainer using a filesystem checkpoint store:

1. Read the exact pointer bytes/version and commit history. Read failures,
   malformed pointers and any nonempty history hold without changing ownership.
2. Recovery requires an existing valid claim with no checkpoint reference and
   a matching training identity.
   Missing identities hold; the earlier D3 draft's identity field is accepted.
3. Advance ownership once, conditional on the exact inspected pointer version.
   A competing claim or checkpoint publication produces `FencedError`; there is
   no takeover retry against the winner. Existing writers retain normal fencing.
4. Record the new epoch and emit G7's existing `checkpoint.claimed` event.

Checking for a committed pointer before takeover matters even when history has
not yet been appended. Calling unrestricted `claim()` first and rejecting a
checkpoint afterwards could fence its healthy owner. This narrower method avoids
that change of ownership. Unreferenced uploads, including sealed manifests, are
not treated as committed progress and are not restored.

Object-store recovery and distributed trainer initialization remain unsupported
by this proposal. Normal object-store fresh/committed-resume behavior is retained.
No metadata or leftover lock files are deleted. In particular, a lock file from
the previous D3 revision is not proof of a stopped process and is not used here.

## Ordinary fresh startup

Normal fresh startup no longer calls `claim_initial`. It keeps the existing
run-ID check and acquires ownership through the existing lazy `claim()` call
at checkpoint save time. A failure during initial evaluation creates no claim.
An existing pointer still makes ordinary fresh startup stop without changing it.
Committed resume continues to use its existing restore/claim path.

This draft additionally proposes optional `initial_identity_sha256` constructor
metadata in G7. G5 supplies it for ordinary initialization; the existing `claim()`
includes it only when creating a previously missing pointer. No extra ownership
write is introduced, and existing claim retry/fencing behavior is retained.
Existing callers that omit it retain their previous metadata. It never adds or
overwrites identity on an existing claim. This additive interface/metadata change
still needs G7 agreement; ordinary startup is not byte-for-byte unchanged.

Claims without a recorded identity remain ineligible for recovery. We do not
infer identity from the new attempt or upgrade legacy claims to make them pass.

## Trainer initialization and checkpoint barrier

After successful explicit recovery, the trainer initializes model, optimizer,
RNG and data stream from the reviewed inputs at step zero. It records old/new
claim epochs in `manifest.json` under `precommit_recovery`, separately from the
training identity. It requests a G7 step-zero checkpoint and waits for its commit
before the first training update. A skipped or failed/unconfirmed save exits 75;
ownership loss exits 78. The step watchdog remains active during that wait.

Normal `--checkpoint-at-start` behavior remains asynchronous. Existing committed
resume keeps its restore, identity and checksum checks. The step-zero snapshot
preserves lazy optimizer initialization so restoring it reproduces uninterrupted
AdamW/Muon training. No checkpoint cadence or production topology changes here.

## What is still pending

- **G7/Max:** agree and review the proposed recovery API, optional fresh-claim
  identity metadata, ownership precondition and
  filesystem semantics. This PR includes the proposed implementation so the
  interface can be reviewed concretely; it is not already supplied by #820.
- **G7 launcher:** #820 still holds `claimed_only`. Keep that hold until agreement.
  Any later opt-in recovery route must be launcher-owned, require confirmation
  that the old attempt stopped, and exercise the real trainer. Do not silently
  enable recovery through arbitrary input-file arguments.
- **G7/G8:** review `checkpoint.claimed` with `recovered_precommit`, the existing
  `CheckpointError`/`FencedError` exit-note causes, and held-job guidance together.
  This revision no longer emits the old `PrecommitRecoveryError` cause; any
  catalog entry added for that earlier draft may need corresponding adjustment.
- **TSAI/G7/G5:** validate the agreed launcher/trainer flow and fencing on the
  target shared filesystem before adoption. Local regression tests do not prove
  cross-node behavior or production readiness. DR2 gains no recovery option.
- **Shivanshu:** review the revised draft. Accepting the simpler direction was
  not approval of this code or of a production run.

## Validation

Tests cover actual filesystem conditional writes; refusal of committed pointers
before history publication; malformed, missing and mismatched claim metadata;
competing claim/commit races without retry; and stale-writer fencing. G5 tests
cover public-API delegation, recovery failure before any optimizer update, and
a watchdog timeout while waiting for the recovered step-zero checkpoint.

End-to-end small-fixture tests recover interrupted initialization with AdamW and
Muon, compare loss traces, then restore the recovered step-zero checkpoint and
compare the final model hash. CUDA tests also exercise the actual KAS V2 head
with bf16 and the watchdog. These are regression checks, not a DR2 or production
acceptance run.

Regression checks additionally cover ordinary startup and committed resume
without any recovery API call, no early ownership claim before the first save,
unchanged rejection of duplicate fresh runs, and optional identity recording
without overwriting existing identity. Fresh-attempt interruptions in recovery
tests now occur after the existing save-time claim, before uploading a checkpoint.

Local validation for this fresh-path revision on 26 Nov 2026:

- Full G5 CPU suite, G8 adapter and G7 initial-claim tests: **313 passed,
  13 skipped, 89 subtests passed**, using PyTorch 2.5.1 CPU.
- Targeted CUDA/checkpoint/adapter/watchdog/G7 interface run: **41 passed,
  22 subtests passed, no skips**, using PyTorch 2.5.1, CUDA 12.1 and an
  RTX 3070 Laptop GPU. Real KAS V2 recovery uses bf16 with AdamW and Muon.
- Existing G7 stale-owner checkpoint and asynchronous snapshot regressions:
  **2 passed**.
- `git diff --check` passed.

These checks do not establish target shared-filesystem or launcher acceptance.
