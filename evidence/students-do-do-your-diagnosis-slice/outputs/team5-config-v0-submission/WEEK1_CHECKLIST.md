# Team 5 Week 1 delivery checklist

Current authoritative task restated by the user, 25 October 2026:

1. configs/config_v0.yaml: defaults and source comments, with size values kept open pending TSAI on 31 October.
2. Small-model harness: one seed reproduces the loss in repeated runs of the same setup.
3. experiments/plan_v0.md: every arm has metric, pass bar and GPU hours; approval by TSAI is required.

Additional instructor clarification: include harness/check_config.py, report every missing value/source, and give Team 7 the config by 27 October.

Gate 1, 31 October: config v0 loads, harness gives repeatable loss, TSAI approves the experiment plan. Inputs: Team 4 KE2 output shape on 27 October; Team 8 logger and alarms on 29 October. These clarify the full task; the earlier two-file handoff did not replace the harness and plan obligations.

## Submission-candidate status

| Deliverable | Present status | Work remaining |
|---|---|---|
| Config v0 | Minimal comment-sourced candidate; size fields open | Review complete field schema with lead/Team 7; add independently justified nonsize settings needed by the new harness |
| Config checker | Implemented; 14 tests passed | Preserve reporting of open sizes; do not confuse parse success with ready-to-train status |
| Small-model harness | Historical engineering prototype exists separately | Remove previous-cohort recipe as authority, define fresh training defaults, add current config/temporary-size-fixture interface, rerun same-seed proof |
| Experiment plan | Draft now included | Review proposed arms/pass bars/compute caps with TSAI; record actual approval |
| KE2 integration | Await Team 4 contract | Implement and test against the agreed reference |
| Monitoring | Local prototype writer exists | Integrate Team 8's actual logger/alarms after delivery |

## Dates

By 27 October: hand Team 7 a versioned, loadable config with source comments, the checker and explicit open-size list. Supply the agreed harness/config/metric interfaces to Teams 6/8. Tiny test dimensions must be separate from final model sizing.

By 29 October: integrate the logger/alarms and repeat checks affected by integration.

By 31 October: record TSAI-provided sizes, show config-load and same-seed harness evidence for the submission revision, and obtain approval for the plan. The gate wording does not require finishing every planned architecture experiment beforehand.

## Provenance boundary

No V4 optimizer/model/training recipe is an approved source for this current-project candidate. Existing experimental artifacts are retained as history, not relabeled or silently promoted. No extra training, lab-repository changes or PR submission were performed during this scope correction.
