# Experiment plan v0

Draft for the Saturday gate. Each arm has a metric, a pass bar, and GPU hours.
The hours below are the CPU smoke test, not the capstone run.

| Arm | What changes | Metric | Pass bar | GPU hours |
|---|---|---|---|---|
| seed-match | Two launches, seed 1234, tiny MoE, a new batch each step | `loss` | The two `losses.txt` files are identical | 0.05 |
| loss-falls | Same tiny run, on a stream of distinct batches | `loss_ntp` | Last step is below the first step, and no value is NaN | 0.05 |
| log-names | Same tiny run | the six names below | Every step writes all six. `gpu_alloc_gb` is read from the CUDA allocator and is 0 on CPU | 0.05 |

Names the harness writes, from the Sunday G5 list. G8 still has to confirm units and cadence:

- `tokens_per_second`
- `loss_ntp`
- `loss_mtp` is a second linear head scored at t+2. It is not a stacked MTP block.
- `loss`
- `lr`
- `gpu_alloc_gb` is `torch.cuda.memory_allocated` after the step, in GiB (bytes / 1024**3; historical field name). This run is CPU, so the value is 0.

Not in this draft: a production learning rate, a model size, or the KE2 output shape. Those stay empty until TSAI and G4 fill them.

## Repeat the accepted seed-match check

Run from repository root with PyYAML, PyTorch and kronecker_embeddings installed.
The configured seed is 1234; use fresh output directories. The CPU smoke fixture
checks repeatability and first-to-last NTP loss reduction, not production quality.

```bash
python teams/05-architecture/harness/train.py --config teams/05-architecture/configs/config_v0.yaml --tiny teams/05-architecture/configs/small/tiny_moe.yaml --device cpu --out /tmp/g5_seed_run_a && python teams/05-architecture/harness/train.py --config teams/05-architecture/configs/config_v0.yaml --tiny teams/05-architecture/configs/small/tiny_moe.yaml --device cpu --out /tmp/g5_seed_run_b && cmp /tmp/g5_seed_run_a/losses.txt /tmp/g5_seed_run_b/losses.txt
```

`cmp` exits 0 without output when the stored traces match. Hold the software,
hardware and thread settings fixed between runs. The unchanged losses.txt format
contains NTP losses rounded to eight decimals; it is not a full-state identity proof.

## Objective clarification (review follow-up)

The optimizer minimizes `loss_ntp + loss.mtp_weight * loss_mtp`. The default weight
1.0 preserves the existing objective. `loss_total` reports that objective before
the update; `loss` remains an NTP alias for existing G8 consumers. See
`harness/metrics_contract_g8.md`. This adds no architecture or efficient-dispatch claim.
