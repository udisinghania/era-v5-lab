## Summary

Enable consolidated training checks by default following TSAI's official Gate 2 A/B and the Architecture lead's decision on #536. This PR is rebased onto main at `4d1bfb2` and narrowed to the accepted checks change.

The trainer collects the total, next-token and MTP loss values across microbatches and reads them together with the pre-clip gradient norm. Nonfinite values raise before the optimizer update. Backward may complete before an invalid loss is reported. The post-update parameter check also runs.

`--no-consolidate-step-checks` selects the #521 baseline checks for reproducibility. The selected path is recorded in the run manifest and checkpoint identity.

The sparse-expert, SDPA, FlashAttention and padding-trim prototypes, their tests, and the multi-variant job files are removed from this diff. The results record retains the official measurements. Attention will be proposed separately, and sparse dispatch needs a different implementation before reconsideration.

## Official evidence

TSAI measured **2,088.1 ms baseline versus 2,072.8 ms consolidated checks**, a **1.007×** before/after ratio. The training loss trace and final model hash matched exactly. See [TSAI's results](https://github.com/theschoolofai/era-v5-lab/pull/536#issuecomment-7033189262) and [the lead's decision](https://github.com/theschoolofai/era-v5-lab/pull/536#issuecomment-7039268094).

## Validation

- **158 passed, 4 skipped** in the current G5 test suite.
- Tests cover default selection, baseline parity, repeated seed 1234, checkpoint/resume, and rejection of nonfinite losses or gradient norms before updating.
- Two five-step BF16 CUDA default runs at seed 1234 matched the baseline loss trace and final model hash on the local T2 smoke at context 256, batch 8, and microbatch 2.
- A one-line G8 logger fixture fix supplies the artifact's `normalize_input` field, required by the current trainer.

The production model and config files match the rebased main tree. The final diff contains the trainer, the official results record, and two test files. The full official raw evidence bundle remains on TSAI's runner host.
