# Optional two-GPU ARC evaluation repeat

Do not interrupt today's single-GPU run. This pack is for a separate fresh session.
No full benchmark, model download or distributed GPU execution was run locally.

## Contents and provenance

Original G9 files from 837769fc6642643c2085d89b7a8984d36cc3f285 are unchanged.
A separate run_arc_2gpu.py imports the official memory/attention patches and uses
lm-eval 0.4.13's HFLM/Accelerate data parallelism. One model copy per GPU; lm-eval
shards documents and gathers per-item metrics. Rank zero alone writes results.json.
No averaging of rank-local accuracies or standard errors. Full result must have
1172 effective/original examples, 25 shots, finite acc_norm and standard error.

Fixed protocol: Qwen/Qwen2.5-1.5B e5dfabbc, 4096 context, BF16, 25 shots,
batch size 1 per GPU, no chat template, no subset, no sample logs. This extension
is not the unchanged upstream run_lm_eval.py entry point: disclose the wrapper
and its hash and obtain G9 acceptance for official submission.

## Tomorrow's steps

1. Download current single-GPU results before ending its session.
2. Import g9_arc_challenge_2gpu_kaggle.ipynb into a fresh Kaggle session.
3. Attach only this code pack; enable Internet and T4 x2.
4. Run setup/dependency/source checks and pinned-weight fetch once.
5. Enable RUN_COMMUNICATION_CHECK and verify ranks on cuda:0 and cuda:1 pass.
6. Only then enable the approved full run using its separate tag.
7. Download g9_arc_2gpu_submission_artifacts.zip. Preserve the first run too.

The parent notebook may already have CUDA initialized; child_env is explicitly
0,1 for the launcher, but a fresh session avoids wasting memory on old processes.
Do not run the existing run_lm_eval.py under accelerate directly: its output
handling is not rank-safe. Do not merely remove CUDA_VISIBLE_DEVICES and assume
one process will split the benchmark. No automatic 2x speedup is promised.
CPU, tokenization and rank synchronization can limit gains. BF16 remains the
approved dtype; failures are not permission to change precision or quantize.

No official evaluation requires this repeat if the first full run is valid.
Keep both scores and investigate differences instead of choosing the better one.
Only the reviewed rotation table row goes into Git; result files/hashes go to G9 chat.

## Sources

- https://github.com/EleutherAI/lm-evaluation-harness/blob/main/README.md
- https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.13/lm_eval/evaluator.py
- https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.13/lm_eval/models/huggingface.py

## Local verification

Eight unit tests cover result scope, shot count, finite metrics, rank-zero-only
writes and overwrite protection. All pass. These test result/I/O guards only;
they do not prove GPU placement, distributed correctness, numerical equivalence
or speedup. Those require the communication check and actual two-GPU run.
