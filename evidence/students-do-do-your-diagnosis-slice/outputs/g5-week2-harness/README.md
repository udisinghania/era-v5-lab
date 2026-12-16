# G5 Week-2 harness candidate — after steps 1 and 2

Use teams/05-architecture/docs/HARNESS_WEEK2.md. T1/T2/T3 and the development
resolution explicitly keep KE tying on. Pending baseline choices remain open.

Current evidence: 39 unit tests pass, no skips. Earlier CPU/GPU/checkpoint smoke
logs used an untied head and predate cleanup; they are historical. Full-vocabulary
tied real-data runtime verification is the next step, not a completed claim.

Only PR_FILES.txt entries belong in Git. No tokenizer/data/checkpoint binaries or
review_history are in the ZIP. Existing lead source is untouched; no push/merge.
