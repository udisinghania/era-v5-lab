# Draft: G5 Week-2 harness — v0, G4 raw table, BPB and T1/T2/T3

Adds a G5-native reference harness while preserving accepted Week-1 and lead-arm
files. Baseline profiles explicitly use tied projected KE representations,
GQA/RoPE, SwiGLU and prescribed sizes. Pending choices block quality runs.

Current validation: 39 unit tests pass, zero skips. Earlier CPU/GPU/resume logs
and FP64 reference checks remain available with their original provenance.
Those runtime logs used an untied smoke head; they do not certify the current
tied baseline. Tied full-vocabulary real-data integration is the next step.

External dependencies: baseline/head/scoring agreements, final cleared holdout,
G8 writer. No completed ablation, full T2/T3 training or quality result claimed.
Prepared with Codex assistance; owner and lead review required before merging.
