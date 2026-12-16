## Summary

Add a batched execution path to the G5 Week 2 trainer based on TSAI's Gate 2 notes. The local checkout did not include TSAI's exact run implementation.

- Batch routed SwiGLU projections with einsum. Keep the loop as the reference path. Skip optimizer updates for routed experts that received no valid targets across the step.
- Batch same-shaped Muon Newton-Schulz updates, following the G6 implementation.
- Check all microbatch losses and the pre-clip gradient norm in one pre-update finite-value verdict. This uses standard PyTorch operations and removes the standalone post-update parameter scan; an optimizer-created nonfinite weight can surface on a later forward pass.
- Use a 4,096-token evaluation batch budget. Add smoke resolution examples with microbatch 2 and microbatch 1 for 32 experts.
- Update two Muon tests to match the provisional arm settings already on main.


## Verification

116 unit tests passed. On the final patch, an end-to-end CUDA smoke completed three EXP-2 Muon training steps, initial and final held-out evaluation, and output writing. The inputs were synthetic. GPU: RTX 3070 Laptop; BF16; context 32; global batch 8; microbatch 2; seed 1234.

Final two steps averaged 522 ms per step; trainer wall time was 6.12 s.

Exact trainer arguments (run in PowerShell from the workspace root with the tested Python environment active):

```powershell
python outputs/g5-batched-week2/teams/05-architecture/harness/train_week2.py --config outputs/g5-batched-week2/teams/05-architecture/configs/arms/exp2_muon.yaml --resolution outputs/g5-batched-week2/teams/05-architecture/configs/small/batched_smoke_resolution.yaml --tokenizer outputs/team5-pilot-tokenizer-v0-2026-11-01/artifacts/tokenizer_v0.json --byte-table outputs/team5-pilot-tokenizer-v0-2026-11-01/artifacts/raw_table_v0_P32.npz --train-data outputs/g5-exp1-cpu-job-evidence-a163b14-2026-11-04/train.jsonl --heldout-data outputs/g5-exp1-cpu-job-evidence-a163b14-2026-11-04/heldout.jsonl --device cuda --seed 1234 --out outputs/g5-batched-week2/final-rule-smoke --smoke --smoke-steps 3 --smoke-seq-len 32 --no-checkpoint
```

The trainer writes its final output to summary.json. Output tail:

```json
  "wall_seconds": 6.120019800000591,
  "timed_out": false,
  "first_ce": 12.031661987304688,
  "last_ce": 4.832726955413818,
  "final_model_sha256": "2a30b319aec166a3410ee9b59acc6eef6b6fd1530615e5f87f1701f5dc0cd1c1",
  "eligible_for_quality_comparison": false
}
```

## Readiness for TSAI compute

The selected path batches expert projections and same-shaped Muon updates. It still reads the routed capacity from the GPU once per MoE dispatch and uses a Python pass over experts after backward to preserve missing-gradient behavior. The loop backend is available as a reference. This is an implementation review; strict compliance with the no-expert-loop / no-avoidable-sync rule and a full-shape benchmark of the submitted job are pending. Use a full-shape run and held-out evaluation before estimating the 90-minute budget.
