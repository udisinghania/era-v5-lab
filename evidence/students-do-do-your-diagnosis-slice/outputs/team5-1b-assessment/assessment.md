# Team 5: 1B model and dataset feasibility

Assessment date: 25 October 2026. User-confirmed hardware: Kaggle T4 x2, 30 accelerator hours remaining. Target: about 1B TOTAL parameters. No training launched; no expanded corpus downloaded or packed.

## Recommendation

Design a roughly 988M-total-parameter dense causal decoder using Kronecker input embeddings exclusively and the local BrahmicTokenizer-131K artifact. Start with an eventual 100M-token pilot, prepare a 1B-token mixed corpus progressively, and reserve a roughly 20B-token training target for a longer project with adequate compute. A 1B-token pool is not a promise to process it in the current allocation. Do not run the prior synthetic/standard-embedding harness as if it implemented this proposal.

## Existing data: verified findings

Read local Session 13 records and traced their paths to sibling Corpus_20M_v1 and Run_20M_50M_v1 directories. Old packing report: 50,000,000 supervised target tokens, 53,689,856 physical positions, context 512, 8,192-token tokenizer. Old validation: 5,049,456 supervised targets. Those counts are not Brahmic token counts.

Read all 33,482 raw records across train/anneal/validation/never_train partitions and counted their text fields with the actual local Brahmic tokenizer in memory. Exact train-only content count: 29,566,764. Exact validation-only content count: 2,940,398. These exclude newly introduced EOS/packing/padding and do not reconstruct the previous assistant-only masks. The raw train data is approximately 0.03 tokens per parameter for a 1B model. It is useful for debugging, insufficient for substantial from-scratch pretraining. Repeating the same documents increases processed tokens, not unique data coverage.

The source mix contains general text, code, Indic, long-context, science/math, reasoning, agentic data and additional FineWeb-Edu/Wikipedia/Cosmopedia documents. Do not blindly carry agentic/instruction loss masks or anneal partitions into base pretraining. Preserve original document grouping and split permissions; never_train and validation remain excluded. Existing licence metadata includes sources with noncommercial restrictions; review eligibility per source rather than treating the prior mix as uniformly unrestricted. This assessment did not establish zero contamination or repeat the prior cleaning audit.

## Tokenizer and embedding compatibility

Local tokenizer: 131,072 vocabulary entries, including 356 special entries. SHA256: 01d968a7970b029c071b29f060abf6104b66168dedf2ff3b1a0290a545739fff. Special IDs from the artifact: BOS 130725, EOS 36, PAD 130726. Confirm the intended document-format policy before inserting them.

All 130,716 normal token pieces map to original ByteLevel bytes and are <=32 bytes; special pieces are also <=32 bytes in this artifact. However, 1,306 normal tokens have raw bytes differing from decode([id]).encode('utf-8'). The current Kronecker helper uses that decode path and can replace incomplete byte sequences. Build the Kronecker byte/length buffers from the reversible ByteLevel byte alphabet and handle special pieces explicitly. Verify buffer equality, token distinctions and embedding/reference gradients before training; do not assume direct helper construction is byte-preserving for this tokenizer.

Use char_dim=256, pos_dim=32, codec dimension=8192, dynamic mode. Cached FP32 codec table alone is 131072 x 8192 x 4 = 4 GiB. Dynamic mode avoids that persistent table but still requires per-batch codec workspace. The Kronecker projection at hidden width 1536 has 12,582,912 trainable parameters.

Use uint32 storage: uint16 cannot represent the full Brahmic vocabulary. A 1B-token flat array takes 4 GB decimal; 20B takes 80 GB, before masks, raw documents, validation, packing metadata and temporary space.

## Model proposal

See config_1b_proposal.json. Dense decoder: 24 layers, hidden width 1536, SwiGLU intermediate 5632, 24 query heads, 8 KV heads, head dimension 64, RoPE, RMSNorm, no projection biases, Kronecker input, separate dense output classifier. Approximate exact analytical total for these assumptions: 987,833,856 trainable parameters.

Breakdown: Transformer body 773,924,352; Kronecker projection 12,582,912; output classifier 201,326,592. The classifier is not an ordinary input embedding. Standard word-embedding tying is incompatible with directly sharing the Kronecker projection as a vocabulary table. A factorized KE output decoder would be a separate architecture decision. Final count must be checked against implemented modules.

Config JSON is a custom design proposal, not a ready-to-load Hugging Face architecture. The sourced YAML required by the lab still needs to remain the authoritative training/config provenance file, or be generated consistently from the agreed configuration. The earlier draft runner is not compatible with this design yet.

## Reference configs: how to use them

All six reference config pages were inspected. They inspire selected components, not a combined plug-and-play architecture.

| Reference | Relevant observation | Decision for proposed Kaggle baseline |
|---|---|---|
| OLMoE 1B-7B | Sparse expert routing; 64 experts, 8 selected; 1B active is not 1B total | Reuse only selected conventional decoder ideas; do not copy total size |
| LFM2.5 24B-A2B | Hybrid convolution/attention and MoE; GQA | GQA inspiration only; omit convolution/MoE initially |
| MiMo V2.6 Flash | Hybrid attention, MoE, multimodal configuration | Isolate later ablations; no multimodal components |
| DeepSeek V4.1 Flash | Specialized compressed attention/routing and multimodal configuration | Requires dedicated code/kernels; omit initially |
| GLM 5.3 Flash | Hybrid linear/sparse attention and additional mechanisms | Later experiment, not an arbitrary JSON merge |
| Kimi K3 | Linear-attention hybrid with specialist mechanisms | Later experiment after correctness baseline |

Reference URLs:
- https://huggingface.co/allenai/OLMoE-1B-7B-0125/blob/main/config.json
- https://huggingface.co/LiquidAI/LFM2.5-24B-A2B/blob/main/config.json
- https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/blob/main/config.json
- https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json
- https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/config.json
- https://huggingface.co/moonshotai/Kimi-K3/blob/main/config.json

## Dataset targets

| Stage | Training tokens counted with Brahmic | Use |
|---|---|---|
| Existing train split | 29.57M content tokens | Compatibility, reproducibility and debugging |
| Proposed pilot | 100M | Early loss curves and systems feasibility; severely undertrained 1B |
| Proposed staged data pool | 1B | Multiple smaller ablations / larger pilot if compute allows; still undertrained 1B |
| Longer-term reference | About 20B | Rough Chinchilla-era 20 tokens/parameter planning reference, not a quality guarantee or fitted law for this architecture |

For scale, the same rough reference suggests 1B tokens for a 50M model, 3B for 150M, 6B for 300M and 20B for 1B. Larger-token training can be appropriate; tokenizer, mixture, objective and inference economics change the optimum. Smaller pilots test wiring but cannot conclusively rank all designs at 1B scale.

Proposed base-pretraining mix (token shares, not document or byte shares):

| Domain | Share | 100M pilot | 1B pool | Candidate sources |
|---|---|---|---|---|
| English educational/general | 40% | 40M | 400M | FineWeb-Edu, eligible Wikipedia subsets |
| Indic natural text | 25% | 25M | 250M | Sangraha with explicit language quotas |
| Code | 20% | 20M | 200M | Permitted CodeParrot/StarCoderData records, preserving licences |
| Math/science | 15% | 15M | 150M | OpenWebMath, relevant educational science, limited Cosmopedia |

This mix is a proposal, not a measured optimum. Choose Indic languages with Team 2 rather than assuming every language is equally represented. Keep instruction/function-calling data separate for an explicit later phase. Do not include benchmark test questions/solutions as training filler. Preserve provenance, deduplicate across sources, create grouped held-out splits before packing, and run Team 9 contamination checks. Reserve a separate approximately 5-10M-token stratified validation set for the pilot, with per-domain/per-language reporting; a smaller fixed subset can support frequent checks. Existing validation may seed it only after policy and overlap review.

Verified candidate dataset cards:
- https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
- https://huggingface.co/datasets/ai4bharat/sangraha
- https://huggingface.co/datasets/open-web-math/open-web-math
- https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus
- https://huggingface.co/datasets/bigcode/starcoderdata (access conditions apply)

## Kaggle feasibility

User confirms T4 x2 and 30 remaining hours. T4 has 16 GB memory per card; two devices do not automatically act as one large allocation. Plain DDP replicates training state. Use FSDP/ZeRO sharding if needed, activation checkpointing, FP16 autocast with loss scaling, small per-GPU microbatches and gradient accumulation. Do not carry the old BF16/FP64 reversible policy over to T4 unchanged. Use attention kernels compatible with the actual T4 environment, not an unverified H100-only implementation.

For the proposed 988M parameters, FP32 weights (4 bytes), gradients (4), Adam moments (8) total roughly 15.8 GB decimal / 14.7 GiB before activations, logits, temporary allocations or communication. Roughly halving persistent states across two devices helps, but gather buffers and actual wrapping determine peaks. A 512-token x 131K-vocabulary logits array alone is about 128 MiB at FP16 per sequence; loss implementations may add FP32 workspaces. Kronecker saves input parameters, not the full output softmax cost. Fitting remains unverified.

A 50-150M version is a lower-risk end-to-end development target; 300M is an intermediate option. A 1B total run is a plausible sharded engineering pilot on two T4s, not a guaranteed complete pretraining run. On the detected local RTX 3070 Laptop 8 GiB, use smaller variants for development; do not extrapolate the 20M model's 62K tokens/s to 1B.

The following are arithmetic scenarios for aggregate throughput across both GPUs, NOT measured performance:

| Aggregate training tokens/s | Tokens in 30 wall-clock hours before overhead | 20B-token wall-clock time |
|---|---|---|
| 1,000 | 108M | 5,556 h |
| 3,000 | 324M | 1,852 h |
| 5,000 | 540M | 1,111 h |

Validation, setup, checkpointing, restarts and debugging reduce processed tokens. Thirty wall-clock hours on two GPUs represents 60 physical GPU-hours; Kaggle's quota accounting must be checked in the actual session. Do not assume the 30-hour counter guarantees 30 uninterrupted dual-GPU wall-clock hours. Use the actual displayed session limit and persist resumable checkpoints across sessions.

Only after training is authorized, run a brief memory/throughput pilot and calculate usable hours x 3600 x measured aggregate tokens/s. Before that, static estimates can support a proposal but cannot promise a trained model's quality or throughput.

Supporting references:
- Scaling reference: https://arxiv.org/abs/2203.15556
- Sharded training: https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html
- T4 specifications: https://www.nvidia.com/en-us/data-center/tesla-t4/
- Kaggle quota/session guidance: https://www.kaggle.com/docs/notebooks and https://www.kaggle.com/docs/efficient-gpu-usage

## Next decisions

Confirmed: 1B total target, Kronecker-only input, Brahmic tokenizer, T4 x2 / 30 hours, no training yet.
Still decide: whether the 1B model must be MoE or a dense baseline is acceptable; target Indic languages; whether this allocation is a week-1 pilot or part of a longer project; desired output-head policy if 'Kronecker only' is intended to constrain the output classifier too. Recommended default is dense baseline plus ordinary untied linear output classifier.

Before dataset expansion, choose the pilot budget and language mixture. Build the 100M pilot first, then expand toward 1B unique tokens only when storage/access and compute justify it. Do not download 20B tokens solely because the nominal model size is 1B.
