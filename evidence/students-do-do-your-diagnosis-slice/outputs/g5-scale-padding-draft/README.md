# G5 Week 2 harness speedup draft

The integrated patch is `../g5-scale-speedup-draft.patch`. It applies from a clean `main` and includes the earlier prototype plus training microbatch right-padding trim. `G5-scale-speedup` already has the combined changes. The draft remains subject to the decisions on #382, #441, and TSAI's patch.

Right-padding widths and the full-batch target count are computed on the CPU. Each training microbatch is cropped to its longest valid window without reordering documents. Evaluation and BPB byte accounting use the existing scorer. `train/input_positions` retains the configured input capacity, `perf/backbone_positions` reports positions actually sent through the model, and `perf/scored_tokens_per_second` measures scored training throughput.

## Reproduce the padding comparison

Run from the Codex workspace in PowerShell. Use fresh output directories.

```powershell
$g = 'D:/github_repos/era-v5-lab/teams/05-architecture'
$a = 'outputs/team5-pilot-tokenizer-v0-2026-11-01/artifacts'
$d = 'outputs/g5-t2-local-timing-2026-11-12'
$py = 'C:/Users/udisi/Documents/Codex/2026-08-01/now/outputs/Assignment_6/.trainenv/Scripts/python.exe'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$common = @(
    "$g/harness/train_week2.py", '--config', "$g/configs/arms/exp2_muon.yaml",
    '--tokenizer', "$a/tokenizer_v0.json", '--byte-table', "$a/raw_table_v0_P32.npz",
    '--train-data', "$d/train.jsonl", '--heldout-data', "$d/heldout.jsonl",
    '--device', 'cuda', '--seed', '1234', '--smoke', '--smoke-steps', '8',
    '--smoke-seq-len', '2048', '--smoke-batch-size', '4', '--smoke-micro-batch-size', '1',
    '--no-checkpoint', '--scale-prototype'
)
& $py @common --no-trim-padding --out outputs/g5-scale-padding-draft/recheck/untrimmed
& $py @common --out outputs/g5-scale-padding-draft/recheck/trimmed
```

The A/B uses the T2 Muon model and the same local fixture, sampling order, and precision on both runs. Compare median `perf/step_ms` across steps 4–8 and verify matched `train/scored_tokens` and `train/utf8_bytes` before interpreting the timing.
