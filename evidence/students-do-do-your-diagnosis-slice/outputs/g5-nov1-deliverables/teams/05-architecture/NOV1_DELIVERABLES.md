# G5 1 November deliverables — review pack

Prepared 31 October 2026. Nothing pushed or merged. No training started.
This pack proposes the plan, attention candidates and G6 arm-config handover due
1 Nov 23:59 IST. It supplements rather than replaces the accepted Week-1 files.

## Read first

1. experiments/plan_v1.md — complete experiment draft, pass bars, seed protocol,
   bounded compute and owners still to assign.
2. docs/attention_candidates.md — three arms, under the four-arm maximum.
3. docs/g6_handover_v1.md and configs/week2 — arm specifications for G6 review.
4. docs/week2_open_decisions.md — blocking agreements and provisional choices.
5. docs/week2_metrics_proposal.md — proposed names/formulas for G8 coordination.

These configs are NOT inputs for the existing train.py or check_config.py. No
production config_v1.yaml, trained result, holdout hash or zero-match result is
fabricated. T1/T2/T3 are included early as planning profiles; runnable support is
due 2 Nov. EXP-5 and T3 winner remain unresolved templates by design.

## Check the planning pack from repository root

```bash
python -m pip install PyYAML
python teams/05-architecture/harness/validate_experiment_pack.py
python -m unittest discover -s teams/05-architecture/tests -p test_nov1_pack.py -v
# Expected nonzero: explicitly rejects a claim that drafts are runnable.
python teams/05-architecture/harness/validate_experiment_pack.py --require-runnable
```

Zero specification errors means file/schema/math checks pass, not model runtime
or scientific approval. The test pattern isolates this contribution from other
existing tests; run the team's full suite after integrating.

## Before submitting

Lead assigns owners and reviews arm/budget proposals. Coordinate G4/G6/G8/data
interfaces. Recheck latest main for overlapping plan/config work. Submit these
files as a reviewed draft contribution, not an approved team decision. Resolve
or explicitly acknowledge blockers in the G6 handover. Do not overwrite the
accepted config_v0.yaml or train.py. The supplied instructor note is the authority;
this pack's 2-seed rule, budgets and pass thresholds require approval.

Source snapshot for prior team observations: de291475 (30 Oct). Live main/PRs
were not refreshed for this pack. No V4 settings were imported.
