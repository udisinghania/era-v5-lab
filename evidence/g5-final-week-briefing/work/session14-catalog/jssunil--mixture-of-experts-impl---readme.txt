# Dense GPT → Mixture-of-Experts by upcycling (ERA V5, Session 14)

> **Start here.**
> - **Task:** train a small dense GPT, convert every FFN into an 8-expert top-2 MoE, and show it **keeps training and reducing loss**.
> - **Results:** [`REPORT.md`](REPORT.md) (analysis) and [`REPORT_results.md`](REPORT_results.md) (auto-generated tables and plots).
> - **How the code works:** [`explainer.md`](explainer.md), with one detailed explainer per file in [`docs/`](docs/).
>
> **Headline:**
> - The converted MoE starts from **exactly** the dense function: the logits match to 2.6e-5, and the val CE matches to 5 decimal places.
> - After the same 2,000 steps it ends at val CE **1.979**, against **1.997** for the dense model continued and **1.995** for a dense model with equal active parameters.
> - Bias balancing kept MaxVio at ≈ 0.02 with **0 dead experts**.
> - The published drop-upcycling recipe (r = 0.5) jumped **+2.43 nats** at this scale and never caught up with plain copies within 2,000 steps. See [REPORT.md](REPORT.md) §2.2–2.4.

## What I built
1. **A dense GPT** (6 layers, d = 256, FFN 1024, 6.90M params) trained on TinyStories until the loss flattens.
2. **Conversion** of every FFN into an MoE with 8 experts and top-2 routing:
   - First, **exact copies**. The logits match the dense model to fp32 rounding, which proves the conversion is correct.
   - Then **drop-upcycling**: a fraction r of each expert's neurons is re-drawn to break symmetry. r is swept over 0, 0.1, 0.25 and 0.5, plus 0.5 with silent new neurons, and each loss jump is measured.
3. **Router:** fp32 (autocast disabled), small random init (std 0.002), and logit noise from 0.1 decaying to 0 over 300 steps.
4. **Balancing:** the bias method (γ = 0.001, frozen for the last 10%) plus a tiny aux loss (1e-4) in every sweep run. An **aux-loss-only** (α = 0.01) ablation runs at the best drop ratio.
5. **Continued training** with a fresh AdamW and a 100-step warmup. The **dense model is continued for the same steps** as the baseline, and there is a **2× wide dense** model matched on active parameters.

| Run | What changes | Final val CE |
|---|---|---|
| `dense_cont` | nothing (dense, fresh optimizer) | 1.9968 |
| `dense_wide` | dense, FFN 2048 (Net2Net), equal active params | 1.9946 |
| **`moe_copy`** | **MoE, r = 0 (plain copy), bias + tiny aux (main)** | **1.9786** |
| `moe_r10` / `moe_r25` | MoE, drop r = 0.1 / 0.25, bias | 1.9806 / 1.9879 |
| `moe_r50z` | MoE, r = 0.5 with silent new neurons, bias | 1.9968 |
| `moe_r50` | MoE, r = 0.5 Drop-Upcycling recipe, bias | 2.0045 |
| `moe_aux` | MoE, r = 0, aux-loss only α = 0.01 | 1.9801 |

The plan was 5 runs with r = 0.5 as the main MoE run. The +2.43-nat conversion jump (see "things that bit") turned the drop ratio into a sweep, and plain copy came out best.

## Files
| File | Purpose | Explainer |
|---|---|---|
| `model.py` | GPT whose `Block.mlp` holds an FFN or a MoE; `param_counts` (total/active) | [docs/explainer-model.md](docs/explainer-model.md) |
| `moe.py` | `FFN`, `MoE` (fp32 router, biased top-k, renormalized gates, dropless dispatch), aux loss, `update_bias`, `maxvio` | [docs/explainer-moe.md](docs/explainer-moe.md) |
| `convert.py` | `upcycle` (copy / drop), `widen_dense` (Net2Net), `convert_model` | [docs/explainer-convert.md](docs/explainer-convert.md) |
| `train.py` | dense and continue phases, balancing schedules, load/MaxVio/dead-expert logging | [docs/explainer-train.md](docs/explainer-train.md) |
| `check_conversion.py` | copy == dense proof, drop jump, parameter table | [docs/explainer-check_conversion.md](docs/explainer-check_conversion.md) |
| `diagnose_jump.py` | where the drop-upcycling jump comes from (r, re-draw style, layer) | [docs/explainer-diagnose_jump.md](docs/explainer-diagnose_jump.md) |
| `analyze_experts.py` | which tokens each expert owns; token-class mix | [docs/explainer-analyze_experts.md](docs/explainer-analyze_experts.md) |
| `make_report.py` | plots + `REPORT_results.md` | [docs/explainer-make_report.md](docs/explainer-make_report.md) |
| `prepare_data.py` | TinyStories → 8K BPE → uint16 `.bin` (reused from Session 13) | [docs/explainer-prepare_data.md](docs/explainer-prepare_data.md) |
| `run_all.sh` | stage runner: test → smoke → dense → check → (diagnose) → continue → aux → analyze → report | [docs/explainer-run_all.md](docs/explainer-run_all.md) |
| `tests/test_moe.py` | 15 CPU unit tests of the invariants | [docs/explainer-tests.md](docs/explainer-tests.md) |

## Reproduce
```bash
pip install -r requirements.txt
bash run_all.sh test smoke        # gates: unit tests + a 1-minute end-to-end run
bash run_all.sh dense check       # dense GPT, then prove the conversion is exact
bash run_all.sh continue
BEST="--drop 0.0" MAIN=moe_copy bash run_all.sh aux analyze diagnose report
```
Data comes from `../disttraining2_pipelinepar/data` (Session 13) when it exists; otherwise `prepare_data.py` builds `data/`. Override with `DATA=...`. Step counts can be overridden with `DENSE_STEPS`, `CONT_STEPS` and `CONT_LR`.

Hardware: RTX 5070 Ti 16 GB, PyTorch 2.7 (cu128), Windows 11 with Git Bash. The tests run on CPU.

## Tests
| Test | What it checks |
|---|---|
| `test_copy_upcycle_reproduces_dense_ffn[k=1,2,4]` | exact copies + renormalized gates ⇒ MoE(x) == FFN(x) (fp64) |
| `test_convert_model_whole_gpt_is_exact` | the whole converted GPT gives the same logits |
| `test_gates_sum_to_one_and_ignore_bias` | the bias changes the choice, never the output weights |
| `test_drop_upcycle_redraws_exact_fraction_with_different_sets` | exactly r·h neurons re-drawn, a different set per expert, the rest copied |
| `test_redraw_down_zero_silences_new_neurons_with_same_choice` | `--redraw_down zero`: same neurons re-drawn, outputs start silent |
| `test_aux_loss_values` | aux = 1 when even, N when collapsed |
| `test_zero_router_collapses_to_one_pair` | why the router isn't initialized to zero |
| `test_small_random_router_spreads_tokens` | the std-0.002 init already uses every expert |
| `test_update_bias_direction` | busy experts go down, idle ones go up; MaxVio formula |
| `test_router_is_fp32_under_autocast` | the router stays fp32 inside a bf16 autocast region |
| `test_gradients_reach_router_and_chosen_experts` | router and experts both learn |
| `test_widen_dense_exact_without_noise_and_close_with_noise` | the Net2Net baseline preserves the function |
| `test_param_counts_by_hand` | total and active counts match hand formulas |

## Implementation notes (things that bit)
- **`x.float()` inside autocast is not fp32.** Autocast re-casts the matmul inputs to bf16. The router runs inside `torch.autocast(enabled=False)`, and a test guards it.
- **The drop-upcycling jump was 20× the guide's "small jump".** `diagnose_jump.py` splits it: +1.1 nats from forgetting half the neurons, ≈ +1.3 from the new neurons' noise, and layer 0 alone +0.76. That turned the single r = 0.5 run into a sweep, and added `--redraw_down zero`.
- **Freezing the bias at 90% of the steps** let MaxVio climb from 0.02 to ≈ 0.09 within 50 steps, which shows the bias is actively holding the balance.
- **Editing `run_all.sh` while bash was running it** broke the run after the last arm had finished, because bash reads scripts as it goes. Don't edit a running script.

## References
Sparse Upcycling (arXiv:2212.05055) · Drop-Upcycling (ICLR 2025) · Switch Transformers (2101.03961) · Auxiliary-Loss-Free Load Balancing (2408.15664) · DeepSeek-V3 (2412.19437) · Demons in the Detail (2501.11873) · ST-MoE (2202.08906) · MegaBlocks (2211.15841) · OLMoE (2409.02060) · Shazeer et al. 2017 (1701.06538) · Net2Net (1511.05641) · TinyStories (2305.07759). Summaries are in the study guide, §20.
