# Read the new config in this order

Use configs/config.json for executable settings WITH sources. reports/resolved_config_for_reading.json shows only the values, making the structure easier to read; it is not an input to the strict checker.

1. Tokenizer: the same Brahmic vocabulary and SHA256 as the existing data. Vocabulary size is not dataset size.
2. Embedding: each token ID retrieves its exact bytes, the deterministic Kronecker codec produces 8,192 features, and a trainable projection maps those to width 96. This is the ONLY input embedding. It is still the supplied reference implementation, not incoming G4 KE2.
3. Reversible body: duplicate the embedding into two width-96 streams. In each of two blocks, add attention of the second stream to the first, then add MoE of that new first stream to the second. Each function has its own pre-RMSNorm. The inverse subtracts these functions in reverse order.
4. Attention: 3 query heads, each 32 channels, sharing 1 K/V head (MQA limiting case). RoPE positions, causal mask, no dropout, one sigmoid gate per query head after attention. This code repeats K/V for reference computation; no optimized fused GQA or inference KV-cache benefit is benchmarked.
5. Latent MoE: use original width-96 states for 4-way router scores. Separately down-project states to width 48. Select 2 of the 4 experts; each is a 48 -> 192 -> 48 SwiGLU network. Weight selected outputs by their original full-softmax probabilities, combine, and project to width 96. Add one always-active full-width shared expert. Count only valid targets, and never drop selected assignments.
6. Output: average the final streams, RMS-normalize, then use a dense 96 -> 131,072 classifier. This classifier alone has 12,582,912 parameters. Exact cross-entropy is split into token chunks of 32 and recomputed in backward; it does not sample a subset of vocabulary.
7. Training: seed 1234; effective batch 4 through microbatch 1 and accumulation; 50 updates; FP32. AdamW excludes norm scales/biases from decay. Peak LR 0.0003, 5 warmup updates, a stable interval, final 10 updates linearly decay to 0.00003. These numeric choices are Team 5 hypotheses, not final TSAI sizes or a previous-cohort recipe.
8. Loss: divide next-token loss by VALID target count, not padded length. Add coefficient 0.01 times router-balancing loss. Next-token and auxiliary losses are logged separately.
9. Diagnostics: pre-clip norm, clipping flag, actual parameter-update/weight norm ratio, expert counts, throughput, allocated memory, finite checks. Flush every 10 steps. These are local logs, not the incoming G8 logger.
10. Repeatability: initialize two fresh runs; compare every loss/evaluation entry and the final tensor fingerprint. Do not compare timing bytes for determinism. Matching losses do not show that the architecture is best.

JSON provenance example:

```json
"latent_dim": {
  "default": 48,
  "source": {
    "ids": ["LATENT", "TEAM5"],
    "reason": "Half hidden width; toy alpha=2."
  }
}
```

LATENT resolves to NVIDIA's paper; TEAM5 makes clear that the particular value 48 is our engineering choice. INSTRUCTOR is reserved for requirements actually supplied by the instructor. Merely recording a source does not imply its author prescribed our value.
