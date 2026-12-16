# val_bpb: packs

**RANDOM WEIGHTS: a plumbing test. These numbers mean nothing.**

- tokenizer sha256 `stand-in`, byte table sha256 `e19a6cae8a6e9e5f74c47748f459df4b156bb61b8cec2af485b439c7132a39b0`
- model config `config.json` (sha256 `26ddfdd643d9f170…`), weights: `random init`
- rule: production (metric_v1 (#971): summed -log2 p / UTF-8 bytes as stored, no cross-doc context; production rule: one leading EOS, final EOS scored (0 bytes))
- vocabulary 131,072 ids; scored ids above p1536's 131,072: 0 of 88
- device cpu, float32, segmentation `bpb@tokwin (16-token windows)`, max docs per pack: all, batch of at most 64 tokens
- text not in NFC: 1 of 4 docs (14 bytes)
- wall time 0.4 s, 229 scored tokens/s

| pack | lane | docs | UTF-8 bytes | scored tokens | bits | bpb | non-NFC docs |
|---|---|---:|---:|---:|---:|---:|---:|
| code-python | code | 1 | 50 | 21 | 293.5 | 5.8703 | 0 |
| en-dclm | english | 2 | 31 | 11 | 231.9 | 7.4803 | 1 |
| ind-kn-sangraha-v | indic | 1 | 690 | 56 | 817.6 | 1.1849 | 0 |

| lane | packs | docs | UTF-8 bytes | scored tokens | bits | bpb pooled (main) | pack mean | non-NFC docs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| code | 1 | 1 | 50 | 21 | 293.5 | 5.8703 | 5.8703 | 0 |
| english | 1 | 2 | 31 | 11 | 231.9 | 7.4803 | 7.4803 | 1 |
| indic | 1 | 1 | 690 | 56 | 817.6 | 1.1849 | 1.1849 | 0 |
| ALL | 3 | 4 | 771 | 88 | 1,343.0 | 1.7419 | 4.8452 | 1 |
