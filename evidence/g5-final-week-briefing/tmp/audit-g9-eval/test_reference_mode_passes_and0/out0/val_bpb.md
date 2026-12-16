# val_bpb: reference

**RANDOM WEIGHTS: a plumbing test. These numbers mean nothing.**

- tokenizer sha256 `stand-in`, byte table sha256 `e19a6cae8a6e9e5f74c47748f459df4b156bb61b8cec2af485b439c7132a39b0`
- model config `config.json` (sha256 `26ddfdd643d9f170…`), weights: `random init`
- rule: lab (metric_v1 (#971): summed -log2 p / UTF-8 bytes as stored, no cross-doc context; lab rule: BOS start, final EOS not scored)
- vocabulary 131,072 ids; scored ids above p1536's 131,072: 0 of 1,980
- device cpu, float32, segmentation `bpb@tokwin (16-token windows)`, max docs per pack: all, batch of at most 64 tokens
- text not in NFC: 0 of 15 docs (0 bytes)
- wall time 4.2 s, 474 scored tokens/s

| slice | bpb | scored tokens | UTF-8 bytes |
|---|---:|---:|---:|
| as | 2.0719 | 268 | 2,069 |
| bn | 1.8449 | 166 | 1,428 |
| code | 5.4236 | 24 | 75 |
| en | 3.9809 | 31 | 120 |
| gu | 1.7234 | 229 | 1,775 |
| hi | 1.5784 | 109 | 825 |
| kn | 1.5724 | 153 | 1,471 |
| math | 3.0742 | 31 | 149 |
| ml | 1.8504 | 160 | 1,302 |
| mr | 1.4945 | 109 | 943 |
| or | 2.3361 | 177 | 994 |
| pa | 2.2232 | 190 | 1,356 |
| sci | 2.5654 | 64 | 352 |
| ta | 1.4810 | 113 | 1,140 |
| te | 1.6708 | 156 | 1,381 |
| ALL | 1.8851 | 1,980 | 15,380 |
