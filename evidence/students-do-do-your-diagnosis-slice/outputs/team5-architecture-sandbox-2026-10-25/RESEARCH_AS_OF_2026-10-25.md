# Architecture research snapshot as of 25 October 2026

This is a curated primary-source review relevant to our experiment, not an exhaustive ranking. Publisher performance claims are not measurements on our hardware. Live pages were checked on this date; this is not a historical archive of every page revision.

## Sources relevant to implemented mechanisms

- [NVIDIA LatentMoE, submitted 26 Jan 2026](https://arxiv.org/html/2601.18089v1), section 3: down-project routed expert inputs, run experts in latent width, aggregate and up-project. The formal router uses the ORIGINAL hidden state, and shared experts remain full width. Our implementation follows that distinction. Width/expert counts, balancing loss and combination with reversibility are Team 5 hypotheses, not NVIDIA's validated recipe. The paper's large-scale quality and deployment gains do not establish gains in our toy run.
- [Gated Attention, submitted 10 May 2025](https://arxiv.org/abs/2505.06708): motivates a query-dependent sigmoid gate after attention. Implemented here as one scalar per query head. No local long-context/stability superiority claim.
- [GQA, submitted 22 May 2023](https://arxiv.org/abs/2305.13245): fewer K/V heads than query heads. Our tiny configuration has one KV head, the MQA limiting case; the optional larger config has two KV heads.
- [Reformer, submitted 13 Jan 2020](https://arxiv.org/abs/2001.04451): reversible residual layers motivate reconstructing activations in backward. Our custom attention-plus-MoE composition is not a reproduction of all Reformer mechanisms; it does not use LSH attention.

## Recent releases worth knowing about

| Primary source | Relevant architectural direction | Decision for this experiment |
| --- | --- | --- |
| [NVIDIA Nemotron 3.5 Super/Lightning release page, 14 Oct 2026](https://research.nvidia.com/labs/nemotron/Nemotron-3.5-Super-and-Lightning/) and [technical report dated 21 Oct 2026](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Super-and-Lightning-Technical-Report.pdf) | Hybrid Mamba/Transformer MoE; MTP and distillation; efficiency-focused quantization | Review source for future experiment planning. Our code is not Nemotron and has no Mamba/MTP/NVFP4 support. |
| [Qwen3.8-Flash-Next publisher article, 27 Aug 2026](https://www.alibabacloud.com/blog/qwen-3-8-flash-next-a-new-architecture-towards-ultimate-cost-efficiency_603501) | Gated DeltaNet + sparse attention, gated residual streams, N-gram embeddings, Muon | Deferred. A new learned N-gram lookup would go beyond our Kronecker-only input constraint. Gated multi-branch residuals are not the same mechanism as reversible coupling. |
| [DeepSeek-V4.1-Flash paper, submitted 17 Sep 2026](https://arxiv.org/abs/2609.19969) | KV-cache compression and efficient long context | Deferred. A short training smoke test does not measure long-context decoding/KV-cache benefits. |
| [Kimi K3 publisher model card](https://huggingface.co/moonshotai/Kimi-K3) | Latent MoE dimension alongside KDA and gated MLA | Confirms latent expert space is a current design direction. Its model card does not authorize borrowing the full architecture or its tokenizer. |
| [GLM-5.3-Flash publisher card](https://huggingface.co/zai-org/GLM-5.3-Flash) | Sparse/linear attention hybrid and manifold-constrained hyper-connections | Deferred. These are distinct implementations, not config-only additions. |
| [MiMo-V2.6-Flash-RL publisher card](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL) | Sparse MoE, hybrid sliding-window backbone and multi-token prediction | Deferred; multimodal/RL capabilities are outside this base-model engineering check. |
| [LFM2.5-24B-A2B publisher card](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B) | Retains earlier LFM2 MoE architecture while expanding context and vocabulary | Study as a separate hybrid-model reference; keep our Brahmic vocabulary and artifact fixed. |

LatentMoE is worth exploring, but it was not first introduced this week. Its January paper predates October's newer Nemotron releases. LatentMoE is expert-side compression; MLA is attention-side compression. Neither is the Kronecker input codec. They address different parts of the model.

## Session 8-14 map

Exact local PDF files, page locations and SHA256 fingerprints are in every config's `_sources` registry. Teaching material is conceptual evidence; Team 5 is explicitly responsible for chosen toy numerical defaults.

| Session | Implemented in this sandbox | Deliberately deferred |
| --- | --- | --- |
| 8 | Causal attention, rotary positions, fewer KV heads | Linear/sparse attention, long context and KV-cache benchmark |
| 9 | Pre-norm/RMSNorm/SwiGLU, explicit dense output classifier, exact chunked CE | Factored output, multi-token prediction |
| 10 | Valid-target normalization, accumulation, deterministic order, gradient/clipping/nonfinite diagnostics | MFU accounting with G6; full precision sweep |
| 11 | AdamW decay groups, WSD demonstration, per-parameter actual update/weight norm ratios | Muon, separate head/factor learning rates and decay sweeps |
| 12 | DDP-capable entry point and explicit backend; local results are single GPU | Validation of this new backward under Kaggle DDP/ZeRO |
| 13 | Two-stream inverse and reconstruction backward with gradient reference checks | Deep/long-context numerical stress, expert/tensor/pipeline parallelism |
| 14 | Top-k experts, FP32 router, shared expert, dropless dispatch, auxiliary balancing and assignment metrics | Production grouped GEMMs, loss-free bias balancing, expert parallel all-to-all |

## What can be concluded

A two-run deterministic check establishes repeatability in its recorded environment. A declining held-out engineering loss establishes that this small run learned something on its fixed subset. Neither establishes language capability, best architecture, NVIDIA-scale efficiency gains, or correctness at arbitrary depth/precision. Combining several mechanisms successfully is an integration result; attributing a gain needs controlled ablations.

Production model sizes remain TSAI decisions. This sandbox does not replace the required YAML file with inline sources, the original plan, or the G4/G8 handoffs.
