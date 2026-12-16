# G5: Week-2 native harness and held-out BPB

**Depends on PR #188. Please merge after #188.**

Adds tokenizer-v0/raw-table validation, deterministic data batching, native GQA/RoPE/SwiGLU MoE, provisional projected-KE tying, held-out BPB, checkpoint/resume support, focused tests and one guide. Preserves existing Week-1 code and all lead-owned arms/plans. Config paths use configs/runtime.yaml, configs/small/smoke_resolution.yaml and configs/open_choices.json. Run metadata takes the lead snapshot from resolved provenance.

- [x] G3 v0 hash matches the repository checksum.
- [x] Dependency and provisional choices documented.
- [ ] Verify combined branch after #188 merges.
- [ ] Fresh T1 training/repeatability and checkpoint-resume execution.
- [ ] Official heldout/G9 evidence and G4-shipped table integration.
- [ ] Agree precise KE tying, RoPE theta, bias/normalization choices; integrate G8 writer.

No quality results, Muon backend, alternate attention or distributed execution are claimed. Review as a draft integration PR.
