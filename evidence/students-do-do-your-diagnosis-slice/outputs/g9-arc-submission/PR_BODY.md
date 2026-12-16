G9 Week 2 rotation: Qwen2.5-1.5B on ARC-Challenge, using the pair and protocol assigned by the G9 lead.

Stacked on #271; preserves its MMLU-Pro row and #251's MuSR row. Once #271 merges, this PR should contain only my added row in `teams/09-evaluation/results/rotation_checks.md`.

## Row
| model @ revision | benchmark | published anchor | ours ± s.e. | Δ (points) | verdict |
|---|---|---|---|---|---|
| Qwen/Qwen2.5-1.5B @ e5dfabbc | ARC-Challenge (`arc_challenge`, 25-shot, `acc_norm`, n=1,172) | 54.7 | 54.78 ± 1.45 | +0.08 | PASS |

## Protocol
- Fixed rule from #198: absolute difference <= 2.0 percentage points, full test set; a FAIL stands.
- Revision `e5dfabbcffd9b0c7b31d89b82c5a6b72e663f32c`; base model, no chat template.
- Full 1,172 test items; 25-shot, normalized accuracy; no `--limit`, no `--log-samples`.
- `harness_code_indic/run_lm_eval.py` from lab commit `837769fc6642643c2085d89b7a8984d36cc3f285`; lm-eval 0.4.13, transformers 5.20.2, torch 2.11.0+cu130.
- Kaggle Tesla T4, one GPU used, bf16, batch size 1, maximum length 4096.
- Exact result: 54.778156996587036%, standard error 1.4544519880633824 points; delta from corrected published 54.7 is +0.078156996587 points.
- Original `results.json` SHA-256: `4b8020fabae8f7207ff05136d8efd884ab9c360fd5095936d2a5b33a7389c759`. Original file and hash must be shared in G9 chat; they are not committed.

## Publisher source and correction disclosure
- Published base-model ARC-C score: **54.7**, Qwen2.5-1.5B column in [Qwen release blog](https://qwenlm.github.io/blog/qwen2.5-llm/). The [technical report, section 5.1](https://arxiv.org/abs/2412.15115) specifies 25 shots.
- The publisher does not specify the metric or standard error; our reported metric is `acc_norm` and our standard error is 1.45 points. This protocol limitation is explicit in the row.
- G9 lead corrected the anchor **after the run**, from 54.01 (incorrectly attributed to Open LLM Leaderboard v2) to 54.7. The result passes the fixed ±2.0-point bar against either number; the verdict is unchanged. No rerun or score selection.
- Non-scoring metadata issue: the harness GPU reporter raises `ValueError('too many values to unpack (expected 5)')` on the two-GPU runtime. Evaluation completed on one Tesla T4; the second GPU was idle.
