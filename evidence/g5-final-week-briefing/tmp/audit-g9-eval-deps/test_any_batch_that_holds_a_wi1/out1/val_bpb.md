# val_bpb: packs

**RANDOM WEIGHTS: a plumbing test. These numbers mean nothing.**

- tokenizer sha256 `stand-in`, byte table sha256 `e19a6cae8a6e9e5f74c47748f459df4b156bb61b8cec2af485b439c7132a39b0`
- model config `config24.json` (sha256 `2da7547cf5844dcc…`), weights: `random init`
- rule: production (metric_v1 (#971): summed -log2 p / UTF-8 bytes as stored, no cross-doc context; production rule: one leading EOS, final EOS scored (0 bytes))
- vocabulary 131,072 ids; scored ids above p1536's 131,072: 0 of 106
- device cpu, float32, segmentation `bpb@tokwin (24-token windows)`, max docs per pack: all, batch of at most 4096 tokens
- text not in NFC: 0 of 4 docs (0 bytes)
- wall time 0.3 s, 334 scored tokens/s

| pack | lane | docs | UTF-8 bytes | scored tokens | bits | bpb | non-NFC docs |
|---|---|---:|---:|---:|---:|---:|---:|
| code-python | code | 1 | 50 | 21 | 293.9 | 5.8781 | 0 |
| en-dclm | english | 2 | 127 | 29 | 471.8 | 3.7148 | 0 |
| ind-kn-sangraha-v | indic | 1 | 690 | 56 | 818.1 | 1.1856 | 0 |

| lane | packs | docs | UTF-8 bytes | scored tokens | bits | bpb pooled (main) | pack mean | non-NFC docs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| code | 1 | 1 | 50 | 21 | 293.9 | 5.8781 | 5.8781 | 0 |
| english | 1 | 2 | 127 | 29 | 471.8 | 3.7148 | 3.7148 | 0 |
| indic | 1 | 1 | 690 | 56 | 818.1 | 1.1856 | 1.1856 | 0 |
| ALL | 3 | 4 | 867 | 106 | 1,583.8 | 1.8267 | 3.5928 | 0 |
