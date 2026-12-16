# G5 harness candidate built around the lead's arm configs

This is the new candidate, replacing the earlier duplicate-profile arrangement.
Read teams/05-architecture/docs/HARNESS_ON_LEAD.md and AFTER_LEAD_MERGE.md.

The lead's configs/arms and accepted files are unchanged. The native harness
reads a canonical arm directly with --config. There are no competing T1/T2/T3
size YAML files. Harness-only runtime choices and plan-linked budgets are separate.

52 tests pass, real-v0 artifact preflights pass for all profiles, and the old
Week-1 checker still reports 0 errors. These are adapter/component checks, not
full-vocabulary tied real-data training or a quality result.

PR #180 is merged; the d15edd8 follow-up still needs target-branch reconciliation. Review actual merged main and rerun before opening
this draft PR. Only PR_FILES.txt files belong in the PR. Lead files in the local
working folder are context; the ZIP excludes them, data and large artifacts.
No commit, push or model experiment was performed in this reorganization.
