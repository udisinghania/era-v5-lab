# Week 14 - Dense to Mixture-of-Experts (upcycling)

> **Assignment:** *Train a Linear model and convert that into an MoE! Your call on model size and data trained on, but must show they continue to train and reduce loss!*

This submission trains a dense GPT on TinyStories, converts ("upcycles") every block's MLP into a sparse Mixture-of-Experts layer halfway through training, and keeps training. Four MoE variants are compared against a dense baseline trained on the same 50M tokens:

| | Plain residual stack | Reversible (midpoint) stack |
|---|---|---|
| **Top-2 of 8 routed experts** | `02_moe.ipynb` | `03_moe_reversible.ipynb` (best) |
| **1 shared + top-1 of 8 routed** | `04_moe_shared.ipynb` | `05_moe_shared_reversible.ipynb` |

`01_base.ipynb` is the dense baseline. Every notebook is submitted already executed (on one A100 in Google Colab), so all outputs, plots and logs are visible without rerunning.

**Result in one line:** in every MoE run the conversion costs **nothing** (val loss changes by at most 0.0002 at the switch) and the MoE **keeps training, cutting val loss by a further 0.31 to 0.34**. The best model, the reversible top-2 MoE, ends at **3.1102 val loss, 0.038 below the dense-only run**, with every expert in use and 7.6 GB peak memory.

---

## 1. Results

All runs: 50M training tokens, the same seed, the same cosine LR schedule, and the same fixed validation windows, so every number below is directly comparable. MoE runs spend 25M tokens dense, then 25M tokens as an MoE.

### Assignment check: the MoE keeps training and reducing loss

| Run | Dense stage (val) | At the switch (no update in between) | Switch change | MoE end | MoE-stage drop | Result |
|---|---|---|---|---|---|---|
| `02_moe` | 10.823 → 3.4873 | 3.4873 → 3.4872 | -0.0001 | 3.1734 | **-0.3138** | PASS |
| `03_moe_reversible` | 10.790 → 3.4530 | 3.4530 → 3.4531 | +0.0001 | 3.1102 | **-0.3429** | PASS |
| `04_moe_shared` | 10.823 → 3.4869 | 3.4869 → 3.4867 | -0.0002 | 3.1770 | **-0.3097** | PASS |
| `05_moe_shared_reversible` | 10.790 → 3.4600 | 3.4600 → 3.4600 | +0.0000 | 3.1278 | **-0.3322** | PASS |

"At the switch" is measured explicitly: val loss on the dense model, convert, then val loss again on the same windows, before any optimizer step. Each notebook's wrap-up cell prints this check.

### All runs

| Run | Final val loss | vs dense | Total / active params | Throughput | Peak memory | Experts < 1% of tokens |
|---|---|---|---|---|---|---|
| `01_base` (dense) | 3.1478 | - | 20.1M / 20.1M | 145k tok/s | 15.3 GB | - |
| `02_moe` | 3.1734 | +0.026 | 53.2M / 24.9M | 103k tok/s | 24.0 GB | 1 / 72 |
| **`03_moe_reversible`** | **3.1102** | **-0.038** | 53.2M / 24.9M | 87k tok/s | **7.6 GB** | **0 / 72** |
| `04_moe_shared` | 3.1770 | +0.029 | 58.0M / 24.9M | 105k tok/s | 22.7 GB | 11 / 72 |
| `05_moe_shared_reversible` | 3.1278 | -0.020 | 58.0M / 24.9M | 87k tok/s | 7.7 GB | 4 / 72 |

"Active" means parameters used per token. All four MoEs use the same active compute (two expert-sized MLPs per token per layer), so they compare directly with each other. Peak memory is at batch 196 x 512 tokens. Run-to-run noise with identical settings is up to about 0.01.

### Validation loss

![Validation loss of all runs](assets/val_loss_all_runs.png)

Left: the whole run. Right: the MoE stage (dotted line = the switch at step 249). Every MoE curve continues smoothly from its dense stage, with no spike.

### Expert load

![Expert load heatmaps](assets/expert_load_heatmaps.png)

Share of tokens each routed expert receives, per layer (32,768 validation tokens; ideal = 0.125). An even colour is balanced, dark cells are starved experts. The top-2 runs (`02`, `03`) are balanced; the top-1 + shared runs (`04`, `05`) show clone collapse in their early layers (see section 8).

### Samples

Each final model continues "Once upon a time" (top-k 50, temperature 0.8, seed 0). The same text is printed by each notebook's wrap-up cell. All five are TinyStories-style and mostly grammatical, which is what a model with about 20M active parameters gives after 50M tokens. Click a run to expand its sample.

<details>
<summary><code>01_base</code> (dense)</summary>

> Once upon a time, there was a big mouse named Timmy. He had the room that the best of new one friends were all the best of things so they had. One day, a big, the kids playing with his friends who was very kind.
>
> As the big, a boy was playing with the garden had a lot of things. He thought it was very proud of things.
>
> Spot's mom and said, "I love we need to clean. But be very clever."
>
> The next day, Timmy went to his friends. They went to the park, and the park was

</details>

<details>
<summary><code>02_moe</code> (top-2 MoE)</summary>

> Once upon a time, there was a pretty baby and was very happy to play the bunny. One day, he started to feel sorry to do. He asked a lot of leaves. His car was so happy that he was too. So, he had a walk.
>
> The boy saw a lot of the man. He thought it was a small and thought it was very proud of things. The boy smiled and smiled and said, "I like a bad toy. Do you can make you a place to others."
>
> The boy was very happy and said, "Ok, I'm a great, but

</details>

<details>
<summary><code>03_moe_reversible</code> (reversible top-2 MoE)</summary>

> Once upon a time, there was a big mouse named Timmy. He had the bunny loved to be careful when he would feel sorry to be careful she loved playing in.
>
> One day, he saw a big tree with a big stick on the lake. He opened the big, a big tree with the tree. He thought it was a loud and thought it was very proud of the tree.
>
> He picked it up to a walk and threw it. He had his friend the tree with the tree and enjoyed the tree. The tree was so happy. From then on, the tree was the lake and

</details>

<details>
<summary><code>04_moe_shared</code> (1 shared + top-1)</summary>

> Once upon a time, there was a big mouse named Timmy. He had the room that he wanted to play with his friends. But he should can make a lot of leaves. His car was very nice and he was too. So, his mom was sad.
>
> One day, Timmy had to play with his knee. He went to a toy car and the car. He decided to play with his mom. He told Timmy and said no. He had his friend and told his mom. He had to play with his room. He said "Don't go."
>
> One day, Tim

</details>

<details>
<summary><code>05_moe_shared_reversible</code> (reversible, 1 shared + top-1)</summary>

> Once upon a time, there was a big mouse named Timmy. He had the bunny loved to be careful when he would feel sorry to be careful and sing. One day, Timmy's mommy saw that he was scared of the park. Benny was sad but he loved his mommy didn't play with the park. Timmy was proud of a toy car. 
>
> Timmy saw a big box to see the box and shiny button. Timmy's mommy said the box with the box. He took him to a long. 
>
> Timmy's mom smiled and said, "I

</details>

---

## 2. How to run

**Requirements:** Python 3.10+, `torch`, `datasets`, `transformers`, `tqdm`, `matplotlib` (the first cell of each notebook runs `pip install`). The device is picked automatically: CUDA, then Apple MPS, then CPU.

Each notebook is standalone: all code is inline, and the first run downloads and tokenizes TinyStories into `data/`.

Run any of `01_base.ipynb` to `05_moe_shared_reversible.ipynb` top to bottom on a GPU. Each one ends with a wrap-up cell that prints the assignment check, a sample story, and a `RESULTS_JSON` line with the run's numbers.

| Notebook | Training wall time on an A100 |
|---|---|
| `01_base` | 5.8 min |
| `02_moe` / `04_moe_shared` | 3.0 min dense + 4.0 min MoE |
| `03_moe_reversible` / `05_moe_shared_reversible` | 3.2 min dense + 4.8 min MoE |

Downloading and tokenizing TinyStories adds about 1 minute the first time.

**GPU memory:** the non-reversible MoEs (`02`, `04`) peak at about 24 GB at batch 196 x 512. On a smaller GPU, pass `micro_batch=` to `train()` (gradient accumulation keeps the same effective batch), or lower `B_FIXED`. The reversible notebooks fit in about 8 GB.

---

## 3. Setup: data, model, training

| | |
|---|---|
| **Data** | [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), GPT-2 tokenizer (vocab 50,257), stories separated by `<\|endoftext\|>`. 51M train tokens, 1M val tokens, stored as `uint16` memmaps. |
| **Dense model** | GPT: 9 layers, 8 heads, width 256, context 512, MLP hidden 1024, tied input/output embeddings, pre-LayerNorm. **20.1M parameters.** |
| **Optimizer** | AdamW, lr 6e-4, weight decay 0.1, betas (0.9, 0.95), grad clip 1.0 |
| **Schedule** | 49-step linear warmup, then one cosine decay over all 498 steps (both stages share it via `step_offset`) |
| **Batch** | 196 x 512 tokens (about 100k tokens per step), fp16 AMP with GradScaler |
| **Budget** | 50M tokens per notebook (498 steps); MoE runs: 249 dense + 249 MoE |
| **Loss** | cross-entropy over the vocab head, chunked 8 ways and checkpointed so the 50k-wide logits never materialise at once |
| **Validation** | the same fixed 40 batches (`VAL_SEED`) at every eval, every 50 steps |

The "linear" model of the assignment is this dense GPT: every block's feed-forward part is a pair of linear layers (`c_fc`, `c_proj`), and that is what gets converted into experts.

---

## 4. How the conversion works

```mermaid
flowchart LR
    A[Dense GPT<br/>25M tokens] --> B[val loss before]
    B --> C[convert_to_moe<br/>every block MLP to SparseMoE]
    C --> D[val loss after<br/>no update in between]
    D --> E[upcycle_optimizer<br/>carry AdamW state]
    E --> F[MoE training<br/>25M tokens, 20-step LR re-warmup]
    F --> G[wrap-up: check, sample,<br/>expert load, RESULTS_JSON]
```

1. **Copy the weights (upcycling).** Every expert starts as a copy of the trained MLP of its block, plus **1% relative noise** (`noise x std` of each tensor) to break symmetry. With top-2 renormalised gates, the MoE then computes the dense MLP, so the switch is lossless.
2. **Fresh router.** Each layer gets a new linear router (fp32, std 0.002 init), so the experts' routing rows already differ and tokens never tie exactly.
3. **Carry the optimizer state.** `upcycle_optimizer` builds the new AdamW and copies the dense run's Adam moments: attention, embeddings and LayerNorms keep theirs, and every expert inherits the moments of the MLP it was copied from. Only the router starts cold.
4. **Re-warm the learning rate** over 20 steps (`rewarmup_steps`), mainly for the cold router.
5. **Continue the same cosine schedule** from step 249 (`step_offset`), not from the start.

Steps 1, 3 and 4 were the fixes for the first version, which spiked at the switch (val 3.48 to 4.34): a fresh AdamW with no warmup moves every trained weight by about one learning rate on its first step, and 0.01 *absolute* noise is about half the weight scale.

### With a shared expert (`04`, `05`)

The MoE output becomes `shared(x) + sum of gate_e * expert_e(x)`, with 1 shared expert and top-1 of 8 routed experts: two expert MLPs per token, the same active compute as top-2. The dense MLP is split between the two paths so the switch stays lossless. `shared_frac` sets the split:

| | `04_moe_shared` (`shared_frac = 0.5`) | `05_moe_shared_reversible` (`shared_frac = 1.0`) |
|---|---|---|
| Shared expert | 0.5 x the MLP | the whole MLP |
| Routed experts | full MLP copies | `c_proj` zeroed: start as no-ops |
| Gate | sigmoid score (starts at about 0.5) | raw softmax probability |
| Balancing | aux loss + bias, gamma = 0.025 | bias only, gamma = 0.01 |

With top-1, renormalised gates would always be 1.0 and the router would get no gradient, hence the raw-probability or sigmoid gates. Each notebook uses the setup that measured best for it (see section 7).

---

## 5. The MoE layer

`SparseMoE` is a drop-in replacement for the block MLP:

```
x --> router (fp32 linear) --> scores = softmax | sigmoid (logits)
                                   |
            selection = top-k (scores + router_bias)     <- bias only steers *which* experts
            gates     = scores of the selected experts   <- bias never changes the weights
                        (renormalised to sum 1 for top-2)
                                   |
out = sum over shared experts of shared(x) + sum over selected experts of gate_e * expert_e(x)
```

| Piece | What it does |
|---|---|
| Experts | 8 per layer, each the MLP's shape (256 -> 1024 -> 256, GELU) |
| Dispatch | per expert: gather its tokens, run the expert, `index_add_` the weighted output back |
| **Bias balancing** | after every step, each expert's selection bias moves by `gamma * sign(mean load - its load)`: starved experts get picked more, overloaded ones less. No gradient, so it also works through the reversible stack. |
| **Aux loss** (`02`, `04`) | Switch-style load balancing, `E * sum(f_i * P_i)` (fraction of tokens x mean router probability), coefficient 0.001 |
| **Router z-loss** (`02`, `04`) | `mean(logsumexp(logits)^2)`, coefficient 0.001, keeps router logits small |
| `moe_report` | prints total vs active parameters and FLOPs per token |
| `expert_load` | share of tokens per expert per layer over 4 val batches, and how many experts get < 1% |

The logged training loss is pure cross-entropy (aux and z terms excluded), so dense and MoE curves compare directly.

---

## 6. The reversible stack

`03_moe_reversible` and `05_moe_shared_reversible` use the Week 13 reversible midpoint integrator instead of plain residual blocks:

```
p_next = p_prev + 2h * f(p_curr),      f(p) = Attn(LN1(p)) + MLP(LN2(p + Attn(LN1(p))))
```

Each step can be inverted (`p_prev = p_next - 2h * f(p_curr)`), so `ReversibleStack` stores **only the final state** and rebuilds every layer's activations during backward. Activation memory is O(1) in depth: the MoE peaks at 7.6 GB instead of 24 GB. The MoE simply replaces the MLP inside `f`. Leapfrog and Hamiltonian variants are also implemented (`KIND`).

Details that matter with MoE:
- **Deterministic routing.** The backward pass recomputes each block, so the router must pick the same experts again. Routing has no capacity limit, the router runs in fp32, and the bias only changes between steps.
- **Same precision in backward.** Autograd runs a custom backward outside autocast. `ReversibleStack.backward` re-enters autocast when the forward ran under it, so the inversion uses the same fp16 maths as the forward. This also made the reversible runs about 50% faster (58k to 87k tok/s).
- **No aux loss.** The per-layer aux loss can't be accumulated safely through the recomputed backward, so these two notebooks balance with the bias only, and `snapshot_routing` records the forward pass's expert counts before backward overwrites them.
- **Checks.** `check_reversibility` (reconstruction error about 1e-5) and `check_gradient_parity` (custom backward vs plain autograd, about 1e-3) run before training and again after the conversion.

---

## 7. Experiment log

| Run | Change | Effect |
|---|---|---|
| 1 | first version | val spiked 3.48 to 4.34 at the switch: fresh AdamW with no warmup, and absolute 0.01 expert noise (about 50% of the weight scale) |
| 2 | relative 1% noise, upcycled AdamW state, 20-step LR re-warmup, global-step plot, pure-CE logging, fp16-consistent reversible backward | switch lossless (change 0.0000); `02` 3.1685, `03` 3.1093; reversible runs about 50% faster |
| 2 | shared expert with zero-init routed `c_proj`, top-1 softmax gates (`04`, `05`) | `04`: 3.1917 with 18 / 72 experts starved; `05`: 3.1176 with 6 / 72 |
| 3 | `02`: `BIAS_GAMMA` 0.01 to 0.02 | **worse**: 3.2117, and 3 / 72 still under 1%, so reverted |
| 3 | `04`/`05`: sigmoid gates, full routed copies, `BIAS_GAMMA` 0.025 | `04` **better**: 3.1770, 11 / 72 starved. `05` **worse**: 3.1414, 16 / 72 (one layer-2 expert took 97.7% of tokens), so `05` reverted |
| 4 (final) | `02` and `05` back on their best settings | `02`: 3.1734, 1 / 72; `05`: 3.1278, 4 / 72 |

Run-to-run noise with identical settings is up to about 0.01 (`01`: 3.1401 / 3.1478; `02`: 3.1685 / 3.1734; `03`: 3.1093 / 3.1102; `05`: 3.1176 / 3.1278). The gamma = 0.02 effect in `02` (+0.04) is clearly real; the sigmoid effect in `05` (+0.014 to +0.024) is smaller but matches its much worse expert load.

---

## 8. What we learned

- **The conversion must be lossless, and the optimizer state matters as much as the weights.** Copying the MLP into the experts was not enough: a fresh AdamW undid much of the dense training on its first step. Carrying the Adam moments over removed the spike entirely.
- **Clone collapse.** All routed experts start as near-copies of one MLP, so the router has little reason to tell tokens apart. With top-1 routing, the per-expert bias moves an expert's selection for *all* tokens at once, and whole layers swing onto one expert. Top-2 (`02`, `03`) avoids this; top-1 + shared (`04`, `05`) suffers from it, mostly in the early layers.
- **Sigmoid gates helped only together with the aux loss** (`04`). With bias-only balancing (`05`) they made the collapse worse.
- **A stronger balancing bias is not free:** doubling it in `02` hurt the loss and did not improve the balance.
- **Best overall: reversible + top-2 MoE (`03`)**, with the lowest loss, the most even expert load (no expert under 2.5% of tokens), and 3x less memory than the non-reversible MoE.
