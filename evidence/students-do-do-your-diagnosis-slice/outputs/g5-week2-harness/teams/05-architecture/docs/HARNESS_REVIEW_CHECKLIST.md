# Owner review before PR

1. Read configs/week2/t1.yaml and smoke_resolution.yaml: fixed sizes versus provisional choices.
2. Read artifacts.py: v0 hash and G4 raw-table binding; understand why baseline rows cannot be relabelled.
3. Follow one short document through data.py: BOS context, next-token targets, window boundary, padding and bytes.
4. Verify BPB on the uniform-vocabulary test: NLL and UTF-8 bytes, not token count alone.
5. Trace hidden -> vocabulary logits -> CE in model.py. Explain both head modes and why tying remains provisional.
6. Inspect selected-token dispatch and its dense-reference output/gradient test.
7. Understand CLI resolution/arm merging; changing G6 base.yaml cannot alter this native model.
8. Reproduce a fresh seed pair and inspect model hashes, not timing rows.
9. Read OPEN_ITEMS and distinguish synthetic smoke text from the final cleared holdout.
10. Review every new file before attaching your name; this candidate was prepared with Codex assistance.

No source is pushed or merged by this package. The lead owns baseline decisions;
this harness is an implementation proposal with evidence and explicit limitations.
