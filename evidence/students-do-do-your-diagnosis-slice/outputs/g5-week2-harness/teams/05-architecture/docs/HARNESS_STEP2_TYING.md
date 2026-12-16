# Step 2 — explicit tied baseline

- T1/T2/T3 set tie_embeddings=true and head_mode=projected_ke2_tied.
- Default smoke resolution now keeps tying on too; no untied fallback.
- Validator rejects an untied baseline or inconsistent tying/head fields.
- An untied capability is preserved only for explicitly labelled EXP-5 at T2;
  that does not grant approval or bypass the quality-run agreement gates.
- Fixed sizes, top-2/shared-expert baseline, lead files and unresolved MTP/RoPE/
  reversibility/scoring choices were not changed.
- Projected KE tying is the implemented formulation. G4/G5 confirmation of that
  formulation remains pending; tying itself is an instructor requirement.
- Three regression tests added. Current suite: 39 pass, zero skips.

No real-data training or full-vocabulary tied runtime was executed in this step.
Earlier untied integration evidence is historical, not proof of this baseline.
Next step: bounded real-data full-vocabulary tied T1 execution and BPB checks.
