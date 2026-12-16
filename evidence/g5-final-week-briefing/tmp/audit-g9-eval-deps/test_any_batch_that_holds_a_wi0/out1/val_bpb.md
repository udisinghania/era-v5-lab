# val_bpb: packs

**RANDOM WEIGHTS: a plumbing test. These numbers mean nothing.**

- tokenizer sha256 `stand-in`, byte table sha256 `e19a6cae8a6e9e5f74c47748f459df4b156bb61b8cec2af485b439c7132a39b0`
- model config `config16.json` (sha256 `26ddfdd643d9f170…`), weights: `random init`
- rule: production (metric_v1 (#971): summed -log2 p / UTF-8 bytes as stored, no cross-doc context; production rule: one leading EOS, final EOS scored (0 bytes))
- vocabulary 131,072 ids; scored ids above p1536's 131,072: 0 of 106
- device cpu, float32, segmentation `bpb@tokwin (16-token windows)`, max docs per pack: all, batch of at most 4096 tokens
- text not in NFC: 0 of 4 docs (0 bytes)
- wall time 0.3 s, 369 scored tokens/s

| pack | lane | docs | UTF-8 bytes | scored tokens | bits | bpb | non-NFC docs |
|---|---|---:|---:|---:|---:|---:|---:|
| code-python | code | 1 | 50 | 21 | 293.5 | 5.8703 | 0 |
| en-dclm | english | 2 | 127 | 29 | 471.5 | 3.7124 | 0 |
| ind-kn-sangraha-v | indic | 1 | 690 | 56 | 817.6 | 1.1849 | 0 |

| lane | packs | docs | UTF-8 bytes | scored tokens | bits | bpb pooled (main) | pack mean | non-NFC docs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| code | 1 | 1 | 50 | 21 | 293.5 | 5.8703 | 5.8703 | 0 |
| english | 1 | 2 | 127 | 29 | 471.5 | 3.7124 | 3.7124 | 0 |
| indic | 1 | 1 | 690 | 56 | 817.6 | 1.1849 | 1.1849 | 0 |
| ALL | 3 | 4 | 867 | 106 | 1,582.6 | 1.8254 | 3.5892 | 0 |
