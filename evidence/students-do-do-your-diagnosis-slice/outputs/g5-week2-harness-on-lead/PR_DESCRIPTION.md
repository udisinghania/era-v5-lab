# Draft: G5 Week-2 harness consuming lead-owned arm configs

Adds a native training/evaluation harness for tokenizer v0, G4 raw tables,
GQA/RoPE/SwiGLU/shared+routed experts and heldout BPB. Accepted Week-1 files and
lead-owned configs/arms/plan are untouched. Sizes and experiment overrides are
resolved from those canonical files rather than duplicated in new profiles.

Harness-only mechanics and plan-linked budgets are separate. The adapter records
source hashes, ignores no unknown arm fields, refuses implicit ratio fallback,
and never inherits G6 implementation defaults. Development choices cannot replace
explicit lead selections. Baseline tying stays enabled; precise KE formulation
and other unresolved choices still require agreement before quality runs.

Verification: 52 tests pass, no skips; real-v0 tokenizer/table preflight for T1/T2/T3;
lead LR-arm resolution and legacy checker pass. Windows/Linux plan line endings
are normalized for portability. Meta construction/counts are recorded. No fresh
full-vocabulary tied training, official holdout result or G8 integration is claimed.

Prepared against d15edd8. Reconcile the d15edd8 follow-up before submission; see
AFTER_LEAD_MERGE.md. Prepared with Codex assistance for owner/lead review.
