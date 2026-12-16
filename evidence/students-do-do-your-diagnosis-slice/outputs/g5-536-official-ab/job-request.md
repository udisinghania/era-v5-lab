# G5 Gate 2 matched trainer A/B for #536

Draft for G5 lead and TSAI review. The staged paths below use the lab job naming convention and need TSAI confirmation.

```text
Team:            05-architecture
Owner:           Udit Singhania (udisinghania)
Lead approval:   pending review by shivman
Question:        What is the median training step-time ratio of each #536 switch against the merged #521 trainer path on the official Gate 2 T2 setup?
Script:          teams/05-architecture/jobs/run_gate2_speedup_ab.py, invoking teams/05-architecture/harness/train_week2.py at #536 head 338852b on top of #521 (6614178)
Command:         python teams/05-architecture/jobs/run_gate2_speedup_ab.py --trainer teams/05-architecture/harness/train_week2.py --output ./out/gate2-speedup-ab --warmup 5 --attention both -- --config teams/05-architecture/configs/arms/exp2_muon.yaml --runtime teams/05-architecture/configs/runtime_fast.yaml --resolution ./inputs/resolution.yaml --tokenizer ./inputs/tokenizer_v0.json --byte-table ./inputs/raw_table_P32.npz --train-data ./inputs/train.jsonl --heldout-data ./inputs/heldout_v1.jsonl --heldout-sources ./inputs/heldout_v1_sources.jsonl --heldout-sha256 ./inputs/heldout_v1.sha256 --heldout-report ./inputs/heldout_report.json --device cuda --seed 1234 --stop-after 20
Config:          T2 exp2_muon.yaml with staged Gate 2 runtime_fast.yaml and the official T2 resolution. Use the official context, batch, microbatch, and optimizer settings from the run manifest.
Inputs:          The original staged Gate 2 train and heldout_v1 splits, tokenizer v0, matching raw P32 byte table, source map, checksum, and decontamination report. TSAI to confirm paths and hashes.
Hardware:        1 GPU of the same type as the official Gate 2 T2 job, with native BF16
Max time:        90 minutes proposed for the complete matrix; TSAI to confirm
Precision:       bf16
Measures:        Median perf/step_ms over steps 6–20, baseline median divided by each variant median, scored tokens/sec, peak GPU allocation, matched workload, loss and model-hash parity, and attention backend
Expected result: All available variants complete the same 20 steps. Report measured ratios without assuming a gain. Record an unavailable backend separately.
Outputs:         comparison.json, commands, logs, and each run's manifest.json, metrics.jsonl, summary.json and loss traces. Keep checkpoints on the worker and return only the evidence bundle, within the lab's 50 MB limit.
Test log:        local-smoke/comparison.json and local-smoke/*.log, from the same runner and #536 source using local fixtures. These files are preparation evidence.
```

The baseline uses the #536 trainer with all candidates off, which runs the merged #521 execution path. Run consolidated checks, sparse experts, automatic global SDPA, and forced FlashAttention one at a time against that baseline. If the target software supports both SDPA modes, verify the kernel selected by automatic SDPA with a separate diagnostic outside the timed window. Label a forced FlashAttention startup failure as unavailable and keep completed results.

Use the same resolved runtime, input hashes, GPU, seed, and measured step IDs across variants. If any measured ratio is close to noise, repeat that pair on the same GPU with fresh outputs and the order reversed if scheduling permits. Post the actual medians and ratios to [#536](https://github.com/theschoolofai/era-v5-lab/pull/536) and `teams/05-architecture/results/gate2_speedup_ab.md`. The lead and TSAI determine which changes proceed.

Use this draft if TSAI requests a job PR. Copy the sibling `run_ab.py` into the job script path above and attach the local smoke evidence. If TSAI runs the staged bundle directly, it can invoke the script from any path by updating the command's first argument.
