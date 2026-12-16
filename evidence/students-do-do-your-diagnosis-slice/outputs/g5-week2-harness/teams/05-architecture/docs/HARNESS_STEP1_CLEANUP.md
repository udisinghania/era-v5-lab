# Step 1 cleanup

- Removed the duplicate MTP-head initialization. One requested MTP head is now allocated once.
- Archived obsolete configs/week2/smoke_choices.yaml outside the PR under review_history.
- open_choices.json now uses model.moe.bias and the actual BPB boundary-policy string.
- Metadata no longer advertises unsupported bias=true; MTP-off weight=0 matches validation.
- Tying is labelled an instructor requirement; its KE formulation is the remaining agreement.
- Added two regression tests. Current unit suite: 36 pass, no skips.

No T1/T2/T3 dimensions, unresolved baseline values, lead source, dataset, training
objective selection or default head selection were changed. This step does not
complete the tied full-vocabulary real-data run. Prior integration evidence is
historical and retains its old source hashes; it was not rerun in this cleanup.
