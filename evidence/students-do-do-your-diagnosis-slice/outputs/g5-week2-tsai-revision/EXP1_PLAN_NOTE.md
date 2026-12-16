Proposed addition to experiments/plan_v1.md, for lead approval before the job request:

## EXP-1 execution harness

All five EXP-1 learning-rate arms and all their seeds use `harness/train_week2.py` from the same tested commit. Do not mix results from `harness/train.py` into this sweep. The Week-1 harness remains a separate smoke test. Submit the sweep only after CPU tests pass, required artifacts/holdout evidence are supplied, and unresolved baseline settings are agreed. Record the harness commit and exact command with each arm's results.

If the lead chooses the old harness instead, replace this proposal explicitly; only one harness may run the complete sweep.
