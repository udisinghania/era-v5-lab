# ZeRO-3 expert-gradient fix — 25 October 2026

Observed error on both ranks: SumBackward0 returned a gradient of shape [0] where [128,256] was expected, during the first tiny DeepSpeed backward pass. DeepSpeed is now installed; this is a different failure from the earlier missing-package error.

The original Top1MoE forward used sum(p.sum()*0.0 for p in expert.parameters()) to give unused experts a graph connection. This reads expert weights outside their owning Linear forward. Under ZeRO-3 those weights can be released/partitioned, so the direct SumBackward path is unsafe. That shortcut was a bug in our integration.

Fix: every expert is invoked through its forward method, even for a zero-token input, and its result is attached with differentiable index_copy. There is no direct sum of expert parameters. Before DeepSpeed initialization, Top1MoE is registered with set_z3_leaf_modules so all descendant expert parameters are gathered/coordinated together.

Documentation: https://deepspeed.readthedocs.io/en/latest/training.html#configuring-zero-leaf-modules ; https://deepspeed.readthedocs.io/en/latest/zero3.html#assumptions

Local regression includes all tokens selecting one expert, checks that each unused expert gets an explicitly shaped zero gradient on CPU and CUDA, and retains the slow-reference forward/gradient comparison and corrupted-output rejection. No optimizer-update run was launched locally. A passing local regression does not establish that multi-GPU ZeRO-3 now passes: the corrected tiny 20-step two-GPU run must verify that.

Use ../kaggle-upload/FIX_ZERO3_MOE.py as a new Kaggle cell. It patches only the working model.py and run.py, preserves JSONL transport fixes and is idempotent for the expected source version. Retry with a fresh output directory and capture worker logs. If successful, repeat with the same patched sources; only then attempt the 100M configuration. For a controlled DDP-vs-ZeRO comparison, generate a fresh DDP reference from the same corrected source revision. Earlier DDP results remain evidence of the earlier source version.
