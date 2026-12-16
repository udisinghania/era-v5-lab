# Dense to MoE: upcycling a small language model

I trained a small GPT-style language model the normal way, then turned it into a
Mixture-of-Experts (MoE) model and kept training it. I wanted to check three things:

- Does the conversion keep what the model already learned?
- Does the MoE keep learning after the conversion?
- Is it better than just training the original model for longer?

Short answer: yes to all three. The loss is the same right after the conversion. The MoE
keeps improving. After the same number of extra steps it ends at a validation loss of
**0.6387**, compared with **0.6469** for the dense model.

Everything is in one notebook, `moe_upcycling.ipynb`. It downloads its own data, runs from top
to bottom, and can pick up where it left off if it is stopped.

## Files

```
moe_upcycling.ipynb        the notebook (already run, all outputs included)
requirements.txt           python packages
runs/final_report.json     all final numbers, config and text samples
runs/<phase>/metrics.jsonl loss logged during training (dense, moe, dense_continued)
runs/<phase>/done.json     summary of each training phase
runs/plots/                the plots shown below
```

## How it works

A transformer block has an attention part and a feed-forward part. The feed-forward part is
two linear layers with a GELU in between:

```
Linear(384 -> 1536) -> GELU -> Linear(1536 -> 384)
```

An MoE layer replaces that one feed-forward network with several of them, called experts,
plus a small router. For every token, the router scores the 8 experts, picks the best 2, and
adds up their outputs weighted by the router's scores. The model gets many more parameters,
but each token only runs through 2 experts, so the compute per token grows much less.

Instead of training the MoE from scratch, I converted the trained dense model. This is called
**sparse upcycling**:

1. Train the dense model.
2. In every layer, copy the trained feed-forward network 8 times. These copies are the experts.
3. Add a new router with small random weights.
4. For each token, rescale the two chosen experts' weights so they add up to 1.

Because the 8 experts are identical and the weights add up to 1, the MoE gives exactly the same
output as the dense model at the start. Training then pushes the experts apart. The router sends
different tokens to different experts, each expert learns from its own tokens, and they slowly
specialise.

Two extra losses keep the router healthy:

- **Load-balancing loss**: stops the router from sending everything to one or two experts.
  It equals 1.0 when all experts are used equally.
- **Router z-loss**: keeps the router's scores small and stable.

## Setup

| | |
|---|---|
| Data | TinyStories: the first 30 MB of the training file and 2 MB of the validation file |
| Tokens | Bytes (vocabulary of 256), so no tokenizer is needed |
| Dense model | 6 layers, width 384, 6 heads, context 256 tokens: **10.84M parameters** |
| MoE model | Same, but every feed-forward layer becomes 8 experts with top-2 routing: **60.49M parameters, 17.95M used per token** |
| Batch | 32 sequences x 256 tokens |
| Optimizer | AdamW, weight decay 0.1, gradient clipping 1.0 |
| Phase 1: dense | 3,000 steps (24.6M tokens). Learning rate warms up to 1e-3, then decays to 1e-4 |
| Phase 2: convert | Copy the feed-forward networks into experts and check that the loss is unchanged |
| Phase 3: MoE | 3,000 more steps. Learning rate warms up from 1e-4 to 3e-4, then decays to 3e-5 |
| Baseline | The dense model trained for the same 3,000 extra steps, with the same learning-rate schedule and the same batches |
| Hardware | One CUDA GPU |

## Results

![Loss over the full run](runs/plots/full_run.png)

| Model | Total params | Used per token | Steps | Validation loss | Tokens/sec |
|---|---:|---:|---:|---:|---:|
| Dense, end of phase 1 | 10.84M | 10.84M | 3,000 | 0.6939 | 47,524 |
| MoE, right after conversion | 60.49M | 17.95M | 3,000 | 0.6939 | - |
| MoE, after 3,000 more steps | 60.49M | 17.95M | 6,000 | **0.6387** | 16,509 |
| Dense, after 3,000 more steps | 10.84M | 10.84M | 6,000 | 0.6469 | 47,975 |

Loss is cross-entropy in nats per byte. A model that guesses randomly scores 5.55.

### What the numbers show

**1. The conversion is lossless.** The dense model's validation loss was 0.693901, and the MoE
right after conversion scored 0.693901. They differ by 3e-9, and the largest difference in any
output value was 1.7e-5. That is just floating-point rounding.

**2. The MoE keeps learning.** It goes from 0.6939 to 0.6387 over the 3,000 extra steps.

**3. There is a small bump right after the conversion, and it comes from the learning rate.**
At step 3,250 the MoE's loss rises to 0.7216. The dense baseline also rises, to 0.7149, even
though nothing about it changed. Both follow the same schedule, which raises the learning rate
from 1e-4 back up to 3e-4 at the start of the continuation. That shakes both models for a
while. From step 3,250 on, both losses go down at every evaluation.

**4. The MoE ends up ahead of the dense model.** It is slightly behind at first, because the
experts start as copies and need time to become different. It overtakes the dense baseline
around step 4,250 and finishes 0.008 lower (0.6387 vs 0.6469).

| Step | 3,000 | 3,250 | 3,500 | 4,000 | 4,250 | 4,500 | 5,000 | 5,500 | 6,000 |
|---|---|---|---|---|---|---|---|---|---|
| MoE | 0.6939 | 0.7216 | 0.7124 | 0.6952 | 0.6859 | 0.6756 | 0.6574 | 0.6444 | **0.6387** |
| Dense (continued) | 0.6939 | 0.7149 | 0.7079 | 0.6936 | 0.6872 | 0.6784 | 0.6629 | 0.6520 | 0.6469 |

**5. It costs speed.** On the GPU the MoE trained at about 16,500 tokens/sec, versus about
48,000 for the dense model, so it was roughly 2.9 times slower per step. Part of that is the
extra experts, and part is the fixed-size expert buffers explained below. So the MoE wins at the
same number of steps, not at the same compute budget.

### The router stays balanced

![Router stats](runs/plots/router_stats.png)

- The load-balancing loss stays around 1.03, which is close to the perfect value of 1.0.
- Router entropy falls from 2.01 to 1.94. The maximum possible is ln 8 = 2.08, so the router
  becomes a little more decisive without collapsing onto a few experts.
- At most 0.55% of routing slots were dropped because an expert's buffer was full, and 0% by the
  end of training.

### How the experts are used

![Expert usage](runs/plots/expert_usage.png)

Right after conversion the random router spreads tokens unevenly. After training, layers 1 to 5
are close to even (1/8 = 0.125 per expert). Layer 0, the first layer, settled on three main
experts that each take about 23% of the tokens.

### The experts specialise

At conversion all 8 experts in a layer are identical. After training, each expert's weights are
about 19-20% away from the average expert in every layer.

In the last layer, the experts split the text by the kind of character. These are the characters
each expert gets more often than normal:

| Expert | Share of tokens | Characters it handles more than usual |
|---|---:|---|
| 1 | 18.9% | new lines, capital letters `H` `A` `O`, `!` |
| 4 | 27.8% | spaces, common letters `T` `b` `w` |
| 5 | 20.2% | capital letters `L` `I` `M` `B`, quotes, full stops |
| 6 | 5.0% | the `<\|endoftext\|>` markers between stories (`\|` `<` `>`) |
| 2 | 5.2% | rare letters `x` `v`, punctuation |

![Routing of one sentence](runs/plots/routing_sentence.png)

### Text samples

Same prompt and random seed for every model, first few lines:

**Dense, after phase 1**
> Once upon a time, there was a little boy named Tom. Tom loved to play outside in the park.
> One day, Tom saw a big bird with a tree and a turn and old dog named Miss Miss.

**Dense, after 3,000 more steps**
> Once upon a time, there was a little boy named Timmy. Timmy loved to play with his toys and
> trucks. One day, Timmy's mom said, "Timmy, we need to give more money."

**MoE, after 3,000 more steps**
> Once upon a time there was a smart king with a nosy back. Every day he would sit to the king,
> running around and talk to it. One day, a very smart cat came to visit the king of the story.

With a 10M-parameter byte-level model, all three produce readable stories with occasional
nonsense. The loss numbers are the better way to compare them.

## Implementation notes

**Fixed-size expert buffers.** The simple way to write an MoE is to loop over experts and give
each one whatever tokens were routed to it. The number of tokens changes every step, so tensor
shapes keep changing. On my Mac's MPS backend this was about 40 times slower, because it keeps
recompiling kernels. GPUs also run faster with fixed shapes. So during training each expert gets
a buffer that holds up to 2 times its fair share of tokens, and all experts run as one batched
matrix multiply. Every token's first choice is placed before any second choice. If a buffer is
full, the extra slot is dropped and the token passes through the residual connection. During
evaluation the buffer can hold every token, so nothing is dropped. That is why the conversion
check is exact.

**Resuming.** Each phase (`dense`, `moe`, `dense_continued`) saves to `runs/<phase>/`: a
checkpoint every 250 steps (weights, optimizer state, step, and the data sampler's random state),
a metrics log, and a `done.json` when it finishes. When you run a phase again, it skips finished
phases and continues unfinished ones from their last checkpoint. To show this, the notebook stops
phase 1 on purpose at step 1,500, throws the model away, and resumes it from the checkpoint:

```
[dense] simulated interruption at step 1500 (checkpoint saved)
[dense] RESUMED from checkpoint at step 1500
```

**Fair baseline.** Both continuation runs start with a fresh AdamW optimizer, use the same
learning-rate schedule, and see exactly the same batches. The only difference is dense vs MoE.

## How to run

A GPU is recommended. The notebook uses CUDA if available, then Apple MPS, then CPU.

```bash
pip install -r requirements.txt
jupyter notebook moe_upcycling.ipynb     # then Run All
```
