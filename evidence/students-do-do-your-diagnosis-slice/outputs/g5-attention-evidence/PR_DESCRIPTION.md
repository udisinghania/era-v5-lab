## Summary

Extracts the SDPA/forced-FlashAttention portion of earlier #536 commit `91e00cd` into a separate opt-in attention PR after #536 merged. Eager remains the default; local/sink attention remains eager. No sparse-expert, optimizer, curriculum or signed-config changes.

## What changes

- Reuses compact-KV SDPA/forced-Flash code and original #536 attention tests.
- Adds `--global-attention eager|sdpa|flash`, recorded in resume identity.
- Rejects unsupported forced Flash instead of silently falling back.
- Adds focused regression tests and a reproducible attention-only timing script.

## Verification

- 168 passed, 4 skipped in the full G5 suite.
- Two seed-1234 CUDA BF16 smoke runs have byte-identical losses and final model hashes.
- CPU FP32 output/gradient agreement, causal masking, gates, local sink preservation and model/optimizer resume verified.
- Local Windows build uses SDPA math and cannot execute forced Flash; fused-kernel target-GPU checks remain pending.

### Exact end-to-end command executed

Run from the follow-up worktree (local fixture paths shown):

```bash
python teams/05-architecture/harness/train_week2.py --config teams/05-architecture/configs/arms/exp2_muon.yaml --tokenizer ../team5-pilot-tokenizer-v0-2026-11-01/artifacts/tokenizer_v0.json --byte-table ../team5-pilot-tokenizer-v0-2026-11-01/artifacts/raw_table_v0_P32.npz --train-data ../g5-exp1-cpu-job-evidence-a163b14-2026-11-04/train.jsonl --heldout-data ../g5-exp1-cpu-job-evidence-a163b14-2026-11-04/heldout.jsonl --device cuda --seed 1234 --smoke --smoke-steps 5 --smoke-seq-len 128 --smoke-batch-size 2 --no-checkpoint --global-attention sdpa --out ../g5-attention-evidence/restored-a
```

The trainer writes its result to summary.json without printing a terminal summary. Last result fields:

```json
{
  "status": "SMOKE",
  "run_id": "909b7ec9d152403f9f36a4ff6aab8f54",
  "steps": 5,
  "wall_seconds": 6.972626700000546,
  "timed_out": false,
  "first_ce": 12.031235694885254,
  "last_ce": 1.0725690126419067,
  "final_model_sha256": "1c27461454fa8cbb1a0c774e4e91d2ccb93749345b67dd902b974ec9239c9f38",
  "eligible_for_quality_comparison": false
}
```

### Timing command

```bash
python teams/05-architecture/notebooks/benchmark_global_attention.py --device cuda --seq-len 1024 --batch-size 2 --repeats 10 --out out/attention_ab.json
```

Local attention-only eager median 9.666 ms; SDPA math median 12.121 ms; before/after 0.797x. This is not a local speedup or an end-to-end step-time claim. Full details in experiments/results/global_attention_followup.md.

## Pending decision

SDPA changes numerical traces. This PR exposes the previously measured alternatives for explicit review; it does not change the signed architecture or choose a quality winner. Matched target-GPU performance, numerical drift, held-out BPB and backend-specific checkpoint/resume acceptance remain with TSAI and G5 lead.
