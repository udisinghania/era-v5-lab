# val_bpb: shards

**RANDOM WEIGHTS: a plumbing test. These numbers mean nothing.**

- tokenizer sha256 `stand-in`, byte table sha256 `e19a6cae8a6e9e5f74c47748f459df4b156bb61b8cec2af485b439c7132a39b0`
- model config `config.json` (sha256 `26ddfdd643d9f170…`), weights: `random init`
- rule: production (metric_v1 (#971): summed -log2 p / UTF-8 bytes as stored, no cross-doc context; production rule: one leading EOS, final EOS scored (0 bytes))
- vocabulary 131,072 ids; scored ids above p1536's 131,072: 0 of 29
- device cpu, float32, segmentation `bpb@tokwin (16-token windows)`, max docs per pack: all, batch of at most 64 tokens
- bytes: docs.parquet n_raw_bytes (the text as stored); tokens: the shards' own; lane checked on every shard; NFC: not checked here (shards hold tokens, not text)
- wall time 0.1 s, 300 scored tokens/s

| pack | lane | docs | UTF-8 bytes | scored tokens | bits | bpb |
|---|---|---:|---:|---:|---:|---:|
| en-dclm | english | 2 | 127 | 29 | 471.5 | 3.7124 |

| lane | packs | docs | UTF-8 bytes | scored tokens | bits | bpb pooled (main) | pack mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| english | 1 | 2 | 127 | 29 | 471.5 | 3.7124 | 3.7124 |
| ALL | 1 | 2 | 127 | 29 | 471.5 | 3.7124 | 3.7124 |
