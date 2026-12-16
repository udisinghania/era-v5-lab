# val_bpb: reference

- tokenizer sha256 `stand-in`, byte table sha256 `e19a6cae8a6e9e5f74c47748f459df4b156bb61b8cec2af485b439c7132a39b0`
- model config `config.json` (sha256 `26ddfdd643d9f170…`), weights: `bd5ab452f550a8c728c3213c8ed1f458a7f12cf0fdf1c59ce98e6767139981ea`
- rule: lab (metric_v1 (#971): summed -log2 p / UTF-8 bytes as stored, no cross-doc context; lab rule: BOS start, final EOS not scored)
- vocabulary 131,072 ids; scored ids above p1536's 131,072: 0 of 1,980
- device cpu, float32, segmentation `bpb@tokwin (16-token windows)`, max docs per pack: all, batch of at most 64 tokens
- text not in NFC: 0 of 15 docs (0 bytes)
- wall time 4.1 s, 484 scored tokens/s

Compared with `metrics.jsonl` (sha256 `de3ce938a9d5d582…`) at step 40. Limits: ALL ±0.001, each group ±0.002; scored tokens and bytes must be equal.

| row | bpb | reference | difference | limit | bpb result | tokens | ref tokens | bytes | ref bytes | counts |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| ALL (pooled) | 1.885063 | 1.886563 | -0.001500 | ±0.001 | **FAIL** | 1,980 | 1,980 | 15,380 | 15,380 | PASS |
| three-group mean | 3.736263 | 3.736263 | +0.000000 | ±0.002 | PASS |  |  |  |  |  |
| english | 3.980884 | 3.980884 | +0.000000 | ±0.002 | PASS |  |  |  |  |  |
| code | 5.423623 | 5.425123 | -0.001500 | ±0.002 | PASS |  |  |  |  |  |
| indic mean | 1.804284 | 1.804284 | +0.000000 | ±0.002 | PASS |  |  |  |  |  |
| slice: as | 2.071945 | 2.071945 | +0.000000 |  |  | 268 | 268 | 2,069 | 2,069 | PASS |
| slice: bn | 1.844930 | 1.844930 | +0.000000 |  |  | 166 | 166 | 1,428 | 1,428 | PASS |
| slice: code | 5.423623 | 5.423623 | +0.000000 |  |  | 24 | 24 | 75 | 75 | PASS |
| slice: en | 3.980884 | 3.980884 | +0.000000 |  |  | 31 | 31 | 120 | 120 | PASS |
| slice: gu | 1.723416 | 1.723416 | +0.000000 |  |  | 229 | 229 | 1,775 | 1,775 | PASS |
| slice: hi | 1.578399 | 1.578399 | +0.000000 |  |  | 109 | 109 | 825 | 825 | PASS |
| slice: kn | 1.572422 | 1.572422 | +0.000000 |  |  | 153 | 153 | 1,471 | 1,471 | PASS |
| slice: math | 3.074219 | 3.074219 | +0.000000 |  |  | 31 | 31 | 149 | 149 | PASS |
| slice: ml | 1.850418 | 1.850418 | +0.000000 |  |  | 160 | 160 | 1,302 | 1,302 | PASS |
| slice: mr | 1.494537 | 1.494537 | +0.000000 |  |  | 109 | 109 | 943 | 943 | PASS |
| slice: or | 2.336058 | 2.336058 | +0.000000 |  |  | 177 | 177 | 994 | 994 | PASS |
| slice: pa | 2.223210 | 2.223210 | +0.000000 |  |  | 190 | 190 | 1,356 | 1,356 | PASS |
| slice: sci | 2.565445 | 2.565445 | +0.000000 |  |  | 64 | 64 | 352 | 352 | PASS |
| slice: ta | 1.480956 | 1.480956 | +0.000000 |  |  | 113 | 113 | 1,140 | 1,140 | PASS |
| slice: te | 1.670829 | 1.670829 | +0.000000 |  |  | 156 | 156 | 1,381 | 1,381 | PASS |

Largest slice difference: 0.000000. **Verdict: FAIL**
