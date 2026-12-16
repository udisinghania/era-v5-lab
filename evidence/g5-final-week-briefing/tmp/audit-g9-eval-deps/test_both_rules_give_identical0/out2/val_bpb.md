# val_bpb: packs

**RANDOM WEIGHTS: a plumbing test. These numbers mean nothing.**

- tokenizer sha256 `stand-in`, byte table sha256 `e19a6cae8a6e9e5f74c47748f459df4b156bb61b8cec2af485b439c7132a39b0`
- model config `config.json` (sha256 `26ddfdd643d9f170…`), weights: `random init`
- rule: lab (metric_v1 (#971): summed -log2 p / UTF-8 bytes as stored, no cross-doc context; lab rule: BOS start, final EOS not scored)
- vocabulary 131,072 ids; scored ids above p1536's 131,072: 0 of 102
- device cpu, float32, segmentation `bpb@tokwin (16-token windows)`, max docs per pack: all, batch of at most 64 tokens
- text not in NFC: 0 of 4 docs (0 bytes)
- wall time 0.3 s, 316 scored tokens/s

| pack | lane | docs | UTF-8 bytes | scored tokens | bits | bpb | non-NFC docs |
|---|---|---:|---:|---:|---:|---:|---:|
| code-python | code | 1 | 50 | 20 | 268.0 | 5.3606 | 0 |
| en-dclm | english | 2 | 127 | 27 | 416.8 | 3.2818 | 0 |
| ind-kn-sangraha-v | indic | 1 | 690 | 55 | 790.0 | 1.1449 | 0 |

| lane | packs | docs | UTF-8 bytes | scored tokens | bits | bpb pooled (main) | pack mean | non-NFC docs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| code | 1 | 1 | 50 | 20 | 268.0 | 5.3606 | 5.3606 | 0 |
| english | 1 | 2 | 127 | 27 | 416.8 | 3.2818 | 3.2818 | 0 |
| indic | 1 | 1 | 690 | 55 | 790.0 | 1.1449 | 1.1449 | 0 |
| ALL | 3 | 4 | 867 | 102 | 1,474.8 | 1.7010 | 3.2624 | 0 |
