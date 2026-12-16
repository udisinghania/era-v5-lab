# Refinement audit: audited Week 1 v2

This revision is separate from `team5-week1-audited`. Scope: current user's four strategic adjustments on 26 Oct. Old source and old evidence remain unchanged; old results do not certify this revision.

| Requested change | Status / implementation | Limits |
|---|---|---|
| Domain-agnostic architecture | PASS: neutral meta target; no required domain names in YAML, schema or checker; generic schedule and ablation plan | Data teams may attach arbitrary labels; architecture does not dictate corpus mix |
| Real local text/token paths | PASS: --data-path and data.dataset_path; JSONL, gzip JSONL, TXT, uint32 BIN, safe PT tensors; shard directory; explicit validation path or document-hash partition | BIN/PT need matching tokenizer pin; no guessing dtype/tokenizer or raw text byte count |
| Fixed chunking and byte accounting | PASS: disk-backed corpus cache, document-isolated windows, preceding-token context, every content token scored; byte-fragment lengths sum exactly | Pretokenized BPB refers to reconstructed UTF-8; raw-source identity requires raw-source validation |
| Deterministic slice/fixture | PASS: isolated torch.Generator sampling and recorded batch fingerprints; bounded document slice plus fixed fixture fallback | Same environment/config/data required; no arbitrary real-batch monotonic-loss promise |
| First-class exact CE/PPL/BPB | PASS: canonical loss/*, train/perplexity, eval/perplexity and eval/bpb, legacy aliases retained | Genuine held-out eval at configured cadence; tiny evaluates each step; evaluation is a fixed capped sample |
| ZeRO-3 / MoE sharding contract | PASS for config/schema/source/invariants; open production stage/buckets and concrete stage-0 tiny override | NOT a running ZeRO-3/EP engine; runner explicitly refuses nonzero stages/multiprocess rather than fabricating success |
| Generic three-stage curriculum | PASS: sourced fractions/length/theta/aux; active lengths, attention theta and loss coefficient applied by stage; checker enforces sum/monotonicity | Tiny length/theta intentionally constant, aux anneals; real changing-length curriculum remains an ablation |
| Native detached activation taps | PASS: resid_mid, mlp_out, moe_router_logits; bounded snapshots, callback-owned copies, optional native probes | Hook observations are sampled; not a claim of complete circuit interpretation |
| Sparse SAE-ready interface | PASS: registration and optional random/trained Top-K reconstruction/L0/dead-window metrics | Random reference is not trained/interpretable; trained checkpoints must meet explicit tensor shapes; probe disabled by default |
| Logit Lens and router health | PASS: final norm/head intermediate CE and KL(final || intermediate), residual cosine, attention entropy, utilization/load/zero-assignment counts, router z | Single-batch zero assignments do not establish persistent dead experts |
| G8 exact dictionary and plan | PASS: updated names, units, labels, cadences, numerical and SAE alarms; general-purpose quantitative arms with GPU-hour estimates | G8 temporal calibration/integration and TSAI approval still pending |
| No XAI package bloat | PASS: original torch/PyYAML/numpy/tokenizers requirements only | Native code remains a reference implementation |

Final verification results are recorded in `evidence/verification.json` and individual run manifests/traces. Review exact tested source hashes, not intermediate debug runs. Actual G4 KE2 adapter, production sizes, G8 integration and TSAI approval remain external dependencies. Base production config intentionally fails on open values; the tiny override must pass 0 errors.
