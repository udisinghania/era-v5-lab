## Summary

Request one 1,221-step frozen C3 rerun of the Gate 2 T2 Muon arm for the Week 3 comparison due Wed 18 Nov. The proposed seed is 1235, to match an existing batched-Muon run. The official setup pins 71bc0fb, TSAI's Gate 2 speed fixes, and runtime_fast.yaml.

## Scoring

Per TSAI, use the original heldout_v1 for both tokenizers and the same 3,775,551 original UTF-8 bytes as the denominator. C3 normalizes 74 of the 1,059 documents internally. The patch validates reconstruction of the normalized text and uses original bytes for aggregate and per-slice BPB. Reuse the matched old Muon score from the original holdout.

## Verification

- Full original holdout preflight passed on all 1,059 documents across 15 slices.
- The local CUDA integration smoke ran three steps through training, evaluation, and output writing in 5.98 s on an RTX 3070 Laptop GPU. It used the local #441 integration, checked-in runtime.yaml, and synthetic decomposed Bengali text at context 32 and batch 2.
- The exact smoke command and final output lines are in [smoke.md](teams/05-architecture/jobs/evidence/2026-11-15-frozen-c3-muon/smoke.md). Final evaluation used 72 original bytes and logged 60 encoded bytes.
- The pinned-base test suite had 111 passes and two known Muon config assertion failures. Full T2 timing on TSAI's runtime and training data remains unverified.

## Before dispatch

TSAI to confirm the matched old seed's final BPB and manifest, stage the exact training file and hash and the runtime/resolution files, verify the effective patch and artifact hashes, and preflight the staged training and holdout files. Record the returned evidence in frozen_tok.md.
