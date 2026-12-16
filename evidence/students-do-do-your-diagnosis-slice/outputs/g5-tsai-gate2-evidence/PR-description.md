## Summary

Land TSAI’s five-file [Gate 2 T2 speed-fix diff](https://github.com/theschoolofai/era-v5-lab/pull/441) on `main`. Verified the five source blob IDs against the published diff at `71bc0fb` and applied that diff onto `85639f0`. The scored-token loss from merged #382 is retained.

- Batch all-token expert projections and apply the existing top-k routing weights.
- Batch same-shape Muon updates and finite checks.
- Use the 4,096-token evaluation budget and release unused CUDA cache around evaluations.
- Carry over the `TOKBPB_SHA` override from TSAI’s source diff.

The `runtime_fast.yaml` job file was supplied separately and is outside this five-file port. Week 3 job requests and seed repeats continue to use the existing pins.

## Verification

The command used an RTX 3070 Laptop GPU with BF16 and local smoke inputs. It used the T2 Muon arm with context 256, batch 4, and microbatch 4. The median training step across steps 4–8 was **410 ms**. This smoke checks execution, and the matched Gate 2 A/B is a separate follow-up.

```powershell
$g = 'outputs/g5-tsai-gate2-speedups/teams/05-architecture'
$a = 'outputs/team5-pilot-tokenizer-v0-2026-11-01/artifacts'
$d = 'outputs/g5-t2-local-timing-2026-11-12'
$py = 'C:/Users/udisi/Documents/Codex/2026-08-01/now/outputs/Assignment_6/.trainenv/Scripts/python.exe'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$out = 'outputs/g5-tsai-gate2-evidence/t2-muon-cuda'
& $py "$g/harness/train_week2.py" --config "$g/configs/arms/exp2_muon.yaml" --tokenizer "$a/tokenizer_v0.json" --byte-table "$a/raw_table_v0_P32.npz" --train-data "$d/train.jsonl" --heldout-data "$d/heldout.jsonl" --device cuda --seed 1234 --out $out --smoke --smoke-steps 8 --smoke-seq-len 256 --smoke-batch-size 4 --no-checkpoint
Get-Content "$out/summary.json"
```

```json
{
  "status": "SMOKE",
  "steps": 8,
  "wall_seconds": 13.071186299959663,
  "timed_out": false,
  "first_ce": 11.801137924194336,
  "last_ce": 6.406534194946289,
  "final_model_sha256": "7cb3721c3cde7ba7d6ada3b7e3c902d89c02e2ca53c689f31a10f981117b0e6f",
  "eligible_for_quality_comparison": false
}
```

The G5 suite reported **129 passed, 2 failed** on both the base and the PR tree. The two existing failures are `test_muon_not_silently_adamw` and `test_muon_rate_and_comparison_remain_pending`. Both check superseded Muon config expectations and are reproducible on the unchanged base.
