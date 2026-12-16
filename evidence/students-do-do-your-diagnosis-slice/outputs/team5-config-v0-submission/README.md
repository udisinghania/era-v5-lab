# G5 complete week-1 submission candidate

Updated 25 October 2026 after the instructor's complete clarification. No previous-cohort architecture/optimizer/curriculum recipe is imported as authority. Current instructor instructions, primary references and explicitly labeled new Team 5 engineering hypotheses supply sources.

## Deliverables by Tuesday 27 October

- teams/05-architecture/configs/config_v0.yaml: standard nested YAML defaults with source comments; model/codec sizes intentionally null pending G4/TSAI.
- teams/05-architecture/harness/check_config.py: reports every missing value or inline source comment; never silently exempts open dimensions.
- teams/05-architecture/harness/train.py: runnable tiny MoE entry point, with its source dependencies.
- teams/05-architecture/configs/tiny_v0.yaml: separately filled engineering control, seed 1234; not TSAI production sizes.
- teams/05-architecture/experiments/plan_v0.md: each arm includes metric, predeclared pass bar and GPU-hour cap; TSAI approval remains pending.
- teams/05-architecture/HANDOFF.md: G6/G7/G8 deliverables, commands and git flow.

G7 receives config v0 on 27 October. G6 receives harness/small configs on 27 October. G8 receives metric names on 27 October. G4 KE2 output shape is due 27 October; G8 logger/alarms are due 29 October. The existing Kronecker reference implementation is not asserted to be G4 KE2.

## Observed verification

Two independently initialized CUDA runs of the newly sourced tiny control, seed **1234**, completed **50 steps each** on RTX 3070 Laptop GPU. Training and validation trace files are byte-identical. All reported losses are finite. NTP loss declined **11.792742 -> 10.945871**; held-out engineering-subset NTP declined **11.810402 -> 11.032306**. Last-10 mean training loss is below first-10 mean. This control has **13,665,120 parameters**, not a production target. See teams/05-architecture/experiments/evidence/seed1234_review.json and both run directories.

Fifteen checker unit tests and nine CPU/CUDA model/reference correctness tests passed. tests/ are inside the team directory so they are staged by the instructor's git-add scope. The filled tiny config returns **0 checker errors**. Main config_v0 currently has **nine intentionally missing model/codec size values and zero missing source comments**; it returns exit 1, correctly. It loads as YAML, but is not yet a launchable production config.

## Saturday 31 October acceptance

- Pending: receive TSAI sizes, fill config_v0 and update source comments; check_config.py must then return 0. Do not make the checker ignore missing fields to manufacture a pass.
- Observed for the tiny control: two seed-1234 runs give an empty per-step loss diff, decreasing loss and no nonfinite reported values.
- Pending: TSAI approval of the experiment plan.
- Pending: KE2 and G8 actual logger/alarm integrations and their checks.

Final architecture/config freeze is **14 November**, followed by dry run 1, dry run 2 and launch config. It is not a 31 October final architecture freeze. Optional DeepSpeed work remains separate from this required week-1 path and is not a prerequisite in the instructor's latest task text.

## Running and review

Install the team's requirements in an appropriate environment. Supply the pinned tokenizer JSON and existing pilot dataset externally; neither token arrays nor the large tokenizer are included in the submission ZIP. Commands are in HANDOFF.md. From the actual lab root:

```text
python teams/05-architecture/harness/check_config.py teams/05-architecture/configs/tiny_v0.yaml
python teams/05-architecture/tests/test_check_config.py
python teams/05-architecture/tests/test_model_correctness.py --tokenizer TOKENIZER_JSON
```

The model tests create a fresh ignored latest_model_correctness.json report under the team experiments/evidence directory. Submitted verification evidence is already preserved separately under experiments/evidence/.

The ZIP contains the team source tree, tests, licence/provenance and small verification logs only. It excludes environments, caches, raw text/token shards, private rosters, trained weights and earlier 100M/Kaggle experiments. This is a local review candidate, not a completed PR. The actual D:/github_repos/era-v5-lab checkout has not been modified. Follow branch -> stage teams/05-architecture -> commit -> push -> gh pr create --repo theschoolofai/era-v5-lab --fill. Shivanshu reviews.
