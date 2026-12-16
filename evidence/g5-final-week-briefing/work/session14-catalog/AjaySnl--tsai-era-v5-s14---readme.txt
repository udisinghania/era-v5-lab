# Session 14 — Dense GPT to Mixture of Experts

**ERA V5 TSAI — Session 14 Assignment**

> **Experiment status:** Executed on Google Colab (Tesla T4 GPU, PyTorch 2.11.0+cu130).
> `session14_assignment.ipynb` is the frozen executed artifact.
> All numerical results come from `results/summary.json` and the corresponding CSV files.
> There are no remaining result placeholders.

---

## Assignment

Train a linear/dense model and convert it into a Mixture-of-Experts model.
Show continued training and loss decrease.

## Interpretation

We interpret "linear/dense model" as a standard pre-norm Transformer baseline
whose feed-forward blocks are replaced by a routed MoE during conversion.
This is our implementation choice, consistent with Session 14's FFN→MoE framing.
The assignment does not explicitly require a Transformer.

## Primary story

A small trained dense Transformer can be converted into a routed MoE using COPY
upcycling, preserving the initial forward computation, and the converted MoE can
continue training stably while its loss decreases.

---

## Architecture

### Dense model

| Parameter | Value | Category |
|-----------|-------|----------|
| D (model dimension) | 256 | Our implementation choice |
| L (transformer blocks) | 4 | Our implementation choice |
| H (attention heads) | 4 | Our implementation choice |
| FFN_H (SwiGLU hidden) | 512 | Our implementation choice |
| CTX (context length) | 128 | Our implementation choice |
| VOCAB | 65 | Tiny Shakespeare char-level |
| Total parameters | 2,640,384 | Result of above choices |
| Weight tying | embed ↔ lm_head | Our choice |
| Bias | None | Our choice |

SwiGLU formula (Session 14, Ch 3): `E(x) = down(SiLU(gate(x)) ⊙ up(x))`

### MoE model

| Parameter | Value | Category |
|-----------|-------|----------|
| N_EXPERTS per layer | 4 | Our implementation choice |
| TOP_K | 2 | Our implementation choice |
| EXPERT_H (expert hidden) | 512 = FFN_H | Required for exact COPY |
| Router std | 0.002 (1/10 scale) | Session 14 Ch 7 motivated |
| FP32 router | Yes | Session 14 Ch 7 motivated |
| Upcycling method | COPY | Our choice |
| Total parameters | 7,363,072 | Result of above choices |
| Active FFN compute per token | ~2× dense | Explicit limitation |

**Why EXPERT_H = 512 = FFN_H:**
For exact COPY upcycling, expert weight shapes must be identical to the dense FFN.
With EXPERT_H=512=FFN_H, no slicing, reshaping, or projection is needed —
the dense weights copy into each expert bit-exactly.

**Router initialization (Session 14, Ch 7 motivated):**
std=0.002 = standard GPT-style scale (0.02) × 1/10.
Session 14 documents that Switch Transformer found this scale gave stable training.
We adopt it as our implementation choice.

---

## COPY conversion invariant

At the moment of conversion, all 4 experts hold weight matrices identical to the
trained dense FFN. For any input x with normalized top-k weights g_i, g_j
satisfying g_i + g_j = 1:

```
y_moe = g_i · E_i(x) + g_j · E_j(x)
      = (g_i + g_j) · E(x)    [all experts identical at conversion]
      = 1 · E(x)
      = E(x)
      = y_dense
```

Gate B6 measured max_abs_diff = 1e-7 (threshold: < 1e-4).

---

## Experiment flow

```
Phase 1:  Train DenseGPT on Tiny Shakespeare (DENSE_STEPS optimizer updates)
              → results/dense_checkpoint.pt
              → results/dense_loss.csv

Gate B:   Load checkpoint → convert to MoEGPT (COPY upcycling)
              → verify 12 checks (B1–B12)
              → results/summary.json (gate_b section)

Gate C:   CLONE = deepcopy(converted MoE)
              → train clone 10 steps (smoke test)
              → verify C1–C7
              → DISCARD clone

Phase 3:  FRESH MoE reconstruction from dense_checkpoint.pt (not the clone)
              → record conversion_loss (step 0, before any optimizer update)
              → train MOE_STEPS optimizer updates
              → record MoE_loss_step_1 (training loss, optimizer update #1)
              → record MoE_loss_final (training loss, optimizer update #MOE_STEPS)
              → results/moe_loss.csv, results/expert_load.csv
```

**Step semantics (Phase 3):**
- Step 0 = conversion state (no optimizer update applied)
- Step 1 = optimizer update #1 (MoE_loss_step_1 is the training loss computed before and used for update #1)
- Step MOE_STEPS = final optimizer update (MoE_loss_final is the training loss computed for update #MOE_STEPS)
- MOE_STEPS = 976 total optimizer updates (Gate C smoke-test steps are not counted)

---

## Results

> All values come from `results/summary.json` (executed notebook, Tesla T4 GPU).

### Environment

| Item | Value |
|------|-------|
| Device | Tesla T4 GPU (CUDA) |
| PyTorch version | 2.11.0+cu130 |

### Dense model (Phase 1)

| Metric | Value |
|--------|-------|
| Total parameters | 2,640,384 |
| DENSE_STEPS (optimizer updates) | 976 |
| Final training loss | 2.36389 |

### Conversion validation (Gate B)

| Check | Result |
|-------|--------|
| MoE total parameters | 7,363,072 (in [7M, 7.8M] ✓) |
| Expert copy bit-exact (gate+up+down, 16 experts) | PASS |
| COPY invariant max_abs_diff | 1e-7 (< 1e-4 required ✓) |
| Per-block copy diff | {0: 1e-7, 1: 1e-7, 2: 2e-7, 3: 1e-7} |
| MoE loss at conversion (B7) | 8.5957 |
| Dense reference loss, same batch (B8) | 8.5957 |
| \|loss_moe − loss_dense\| | 0.0 (< 0.05 required ✓) |
| Router gradient at symmetric state (B12) | [0.0, 0.0, 0.0, 0.0] (zero expected ✓) |

### Smoke test (Gate C)

| Check | Result |
|-------|--------|
| C1–C4 (hard checks) | PASS |
| Max raw grad norm before clipping (C5) | 17.5177 |
| Expert utilization across 10 steps (C6) | see `results/expert_load.csv` |
| Router gradient at step 1 (C7) | [0.0, 0.0, 0.0, 0.0] |

C7 is diagnostic only. The router gradient was measured before optimizer update #1.
Zero is valid at the symmetric COPY state, because all experts are identical and the
loss is locally independent of the router at that point.

### MoE training (Phase 3 + Gate D)

| Measurement | Value |
|-------------|-------|
| conversion_loss (step 0) | 2.42248 |
| MoE_loss_step_1 (training loss, optimizer update #1) | 2.40862 |
| MoE_loss_final (training loss, optimizer update #976) | 2.25994 |
| **R2: loss decreased** | **PASS** (2.42248 → 2.25994, delta = −0.16254) |
| **R1: stable (no NaN/Inf/divergence)** | **PASS** (all 976 optimizer updates) |
| Gradient norm range (post-clip) | [2.1824, 3.0571] |

**R1 detail:** `all_losses_finite = true`, `all_grads_finite = true`,
`all_params_finite = true`, `first_fail_step = null`.
No NaN or Inf was recorded at any of the 976 optimizer updates.

**R2 detail:** The overall trend was downward (2.42248 → 2.25994). The loss was not
monotonically decreasing — individual logged steps fluctuated (e.g., step 200 logged
higher than step 100). The R2 requirement is satisfied by the final training loss
being lower than the conversion loss; it does not require a monotonic decrease.

---

## Observed routing behavior

No auxiliary load-balancing loss was used. The measured expert-load distribution
became substantially imbalanced during the 976-step MoE run. Imbalance was present
from the first logged step (step 100) and persisted throughout training.

At the final logged step (step 976), MaxVio by layer:

| Layer | MaxVio at step 976 | Pattern |
|-------|-------------------|---------|
| 0 | 0.461 | Moderate and stable (~0.40–0.55 throughout) |
| 1 | 0.974 | Near-maximum throughout (~0.97–0.99) |
| 2 | 1.000 | Maximum throughout (1.0 at every logged step) |
| 3 | 1.000 | Maximum throughout (1.0 at every logged step) |

MaxVio = 1.0 means the top-k assignment is maximally concentrated: two experts
receive all token selections while the other two receive none. This is the
maximum possible imbalance given top-2 routing over 4 experts.

This is reported as an observed routing characteristic of this specific experiment.
The experiment does not interpret this as evidence of semantic expert specialization.

**Note on entropy vs. MaxVio:** Router entropy and MaxVio measure different aspects of routing. Entropy is computed from the router's softmax probability distributions, while MaxVio is based on top-k assignment counts. The observed entropy remained relatively high in several layers, with values approaching the maximum of ln(4) ≈ 1.386, while MaxVio simultaneously reached 1.0 in Layers 2 and 3. Thus, a relatively diffuse soft probability distribution can coexist with highly concentrated top-k selections; the two metrics need not move together.

---

## Active compute note

With EXPERT_H=512 and TOP_K=2, two complete 512-wide expert FFNs are evaluated
per token. Active MoE FFN computation is approximately 2× the dense baseline.
We chose EXPERT_H=512 to enable exact COPY upcycling without modifying the dense
weight matrices. **The assignment does not require compute efficiency, and this
experiment makes no efficiency claim.**

## Limitations

1. **Scale:** 2.64M dense / 7.36M MoE total parameters. Findings at this scale
   may not generalize to production MoE systems.
2. **Active compute:** ~2× dense FFN per token (TOP_K=2, EXPERT_H=FFN_H=512).
3. **Task:** Char-level language modeling on a small dataset (~1.1M chars).
4. **Expert count:** N=4 with top-2. Session 14 discusses models with 128–460 experts;
   N=4 is a demonstration, not a production configuration.
5. **No load balancing:** No auxiliary loss was used. Routing utilization is reported
   from `results/expert_load.csv`.
6. **COPY initialization:** All 4 experts start identical; any divergence between
   experts can only arise during continued MoE training. Semantic specialization
   is not verified.
7. **No controlled comparison:** Dense and MoE phases differ in architecture and
   optimizer state, and the MoE phase starts from a converted dense checkpoint.
   This experiment does not constitute a controlled performance comparison.

## What this experiment does NOT claim

- MoE is more compute-efficient than dense (it is not at this configuration)
- MoE outperforms the dense model (not measured as a controlled comparison)
- Individual experts necessarily specialize semantically (not verified)
- Results scale to large MoE systems (100+ experts, production scale)
- The Transformer interpretation of "linear model" was required by the instructor

---

## Files

| File | Description |
|------|-------------|
| `gen_notebook.py` | Generates `session14_assignment.ipynb` |
| `session14_assignment.ipynb` | Executed Colab notebook — frozen artifact |
| `validate.py` | Standalone: loads `dense_checkpoint.pt`, runs deterministic COPY conversion, runs Gate B checks and Gate C smoke test, reports results |
| `results/dense_checkpoint.pt` | Saved DenseGPT after Phase 1 |
| `results/dense_loss.csv` | step, loss, grad_norm (Phase 1) |
| `results/moe_loss.csv` | step, loss, grad_norm (Phase 3) |
| `results/expert_load.csv` | step, layer, e0–e3 loads, MaxVio, entropy |
| `results/summary.json` | All headline numbers |
| `results/loss_and_load.png` | Loss curves + expert load plot |
| `results/moe_routing_stats.png` | MaxVio and router entropy evolution |
