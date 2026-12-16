# Small G5 review-follow-up PR

This is a proposed change set, not a replacement bundle. Only the seven paths in CHANGED_FILES.txt belong in the repository PR. README.md, PR_DESCRIPTION.md and changes.patch here are local preparation aids.

## Apply safely

Start on an up-to-date lab checkout. Create a new branch using your team's branch convention. From that checkout, run `git apply --check <absolute-path-to-changes.patch>` first. If it fails, the base has changed: review the diff and port the edits; do not overwrite updated files wholesale. If it succeeds, run `git apply <absolute-path-to-changes.patch>`.

Review `git diff` before staging. New files may initially be untracked. Stage only the paths in CHANGED_FILES.txt. Do not commit this whole wrapper folder or the ZIP. No push or remote PR has been performed.

## Verify from repository root

Use a Python environment containing PyTorch, PyYAML and the team's Kronecker dependency. Keep the accepted configs/small/tiny_moe.yaml from main; this change set does not modify it.

```bash
python teams/05-architecture/harness/check_config.py teams/05-architecture/configs/config_v0.yaml
python teams/05-architecture/harness/check_config.py teams/05-architecture/configs/config_v0.yaml --tiny teams/05-architecture/configs/small/tiny_moe.yaml
python -m unittest discover -s teams/05-architecture/tests -v
```

Then run the seed-match command in experiments/plan_v0.md, using fresh output directories. Fixed environment/thread settings are needed when comparing with earlier baseline evidence. Unit tests require the real Kronecker dependency; they do not silently skip its absence.

## Why this is narrow

Preserves the group's settings-list schema, existing metric meanings and accepted smoke architecture. Addresses review notes 1 and 3. Note 2 and the instructor's new Week 2 requirements remain explicitly pending.
