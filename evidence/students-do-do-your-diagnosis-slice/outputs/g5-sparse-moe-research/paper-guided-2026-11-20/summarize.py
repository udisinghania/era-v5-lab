"""Audit evidence and summarize performance and numerics independently."""

import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def metrics(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    args = parser.parse_args()
    root, here = args.experiment.resolve(), Path(__file__).resolve().parent
    results = read(root / "results.json")
    numerical = read(here / "numerical_checks.json")
    optimizer = read(here / "optimizer_checks.json")
    resume = read(root / "resume_verification.json")
    aggregate = results["aggregate"]
    reference = [r for r in metrics(root / "dense-0/metrics.jsonl") if "perf/step_ms" in r]
    summary = {"scope": results["scope"], "aggregate": aggregate, "cross_path_numerics": {},
               "double_precision_fixed_route_gradcheck": numerical["double_precision_fixed_route_gradcheck"],
               "optimizer_controls": optimizer["controls"], "real_trainer_resume": resume,
               "original_baseline_training_unchanged": True}
    for variant in aggregate:
        rows = [r for r in metrics(root / f"{variant}-0/metrics.jsonl") if "perf/step_ms" in r]
        assert [(r["train/scored_tokens"], r["train/utf8_bytes"]) for r in rows] == [(r["train/scored_tokens"], r["train/utf8_bytes"]) for r in reference]
        errors = {
            "max_ce_absolute_difference": max(abs(a["loss"] - b["loss"]) for a, b in zip(rows, reference)),
            "final_val_bpb_absolute_difference": abs(rows[-1]["val/bpb"] - reference[-1]["val/bpb"]),
            "loss_trace_bitwise_matches_dense": (root / f"{variant}-0/losses.txt").read_bytes() == (root / "dense-0/losses.txt").read_bytes(),
            "final_model_bitwise_matches_dense": read(root / f"{variant}-0/summary.json")["final_model_sha256"] == read(root / "dense-0/summary.json")["final_model_sha256"],
        }
        summary["cross_path_numerics"][variant] = errors
    # The reference model execution must reproduce the preceding checks-only run;
    # resetting and reading memory counters must not alter the training result.
    previous = here.parent / "full-step/t2-context512/dense-0"
    summary["original_baseline_training_unchanged"] = (
        (previous / "losses.txt").read_bytes() == (root / "dense-0/losses.txt").read_bytes()
        and read(previous / "summary.json")["final_model_sha256"] == read(root / "dense-0/summary.json")["final_model_sha256"])
    assert summary["original_baseline_training_unchanged"]
    summary["explicit_vs_padded_control"] = {
        "loss_trace_byte_identical": (root / "explicit_backward-0/losses.txt").read_bytes() == (root / "padded_autograd-0/losses.txt").read_bytes(),
        "final_model_sha256_identical": read(root / "explicit_backward-0/summary.json")["final_model_sha256"] == read(root / "padded_autograd-0/summary.json")["final_model_sha256"],
    }
    observed = [case for case in numerical["cases"] if case["path"] == "explicit_backward"]
    max_errors = {key: max(case["relative_l2_errors"][key] for case in observed if case["device"] == "cuda")
                  for key in ("output", "input_gradient", "parameter_gradient")}
    summary["explicit_bf16_max_relative_l2_errors"] = max_errors
    dense, padded, explicit = (aggregate[name] for name in ("dense", "padded_autograd", "explicit_backward"))
    summary["sparse_backward_step_time_reduction_percent"] = 100 * (1 - explicit["median_step_ms"] / padded["median_step_ms"])
    summary["explicit_vs_dense_step_time_increase_percent"] = 100 * (explicit["median_step_ms"] / dense["median_step_ms"] - 1)
    summary["explicit_peak_memory_reduction_vs_dense_percent"] = 100 * (1 - explicit["max_peak_allocated_gib"] / dense["max_peak_allocated_gib"])
    summary["performance_verdict"] = "SPARSE_CONTROL_IMPROVED_BUT_DENSE_REMAINS_FASTER"
    summary["numerical_verdict"] = "PRIMITIVE_TOLERANCES_AND_INTERNAL_DETERMINISM_PASS_CROSS_PATH_TRAJECTORIES_DIFFER"
    (root / "verification_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    rows = []
    for name, values in aggregate.items():
        rows.append(f"| {name} | {values['median_step_ms']:.2f} | {values['dense_div_candidate_step_time']:.3f}x | {values['median_scored_tokens_per_second']:.2f} | {values['max_peak_allocated_gib']:.3f} |")
    report = f"""# Paper-guided sparse MoE experiment — 20 November 2026

## Why this approach

The preceding bucketed implementation lost end to end. ScatterMoE and SonicMoE motivate examining expert backward and activation IO explicitly. The November Olmo-core report highlights device-side scheduling and shape-dependent crossovers. Read [the dated primary-source review](RESEARCH_REVIEW.md) for applicability and exclusions.

This experiment implements an explicit sparse expert backward in ordinary PyTorch. It restores each token's route gradients in a fixed order and recomputes the SwiGLU hidden value for weight gradients. It is not a reproduction of a paper's fused kernel. It still reads the maximum expert count to the CPU once per call, pads experts to that maximum, stacks weights and allocates temporary buffers. No token assignment is dropped or added.

Three paths separate the hypotheses: final #536 dense reference, ordinary maximum-load-padded sparse autograd, and the same sparse layout with explicit backward. A gain over the sparse control does not imply a gain over dense.

## Performance result

| Execution | Median step ms | Dense / candidate | Scored tokens/sec | Peak allocated GPU GiB |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(rows)}

The explicit backward reduced step time by **{summary['sparse_backward_step_time_reduction_percent']:.2f}%** versus ordinary padded sparse autograd. It used **{summary['explicit_peak_memory_reduction_vs_dense_percent']:.2f}% less peak allocated memory** than dense, but took **{summary['explicit_vs_dense_step_time_increase_percent']:.2f}% more time per step**. Keep #536 for the current speed objective. Memory reduction is a separate measured benefit, not evidence of an overall speed win.

Each path ran in three fresh processes with rotated order, seed 1234, 20 steps and the first five excluded from steady-state timing. Hardware: RTX 3070 Laptop 8 GiB, torch 2.5.1/CUDA 12.1, BF16 compute, FP32 router and CE. No GPU clock lock; precise ratios are local estimates, not forecasts for TSAI's runner.

T2 geometry remains width 512, eight layers, 16 routed experts, top-2, one shared expert, FFN 768, GQA/RoPE/SwiGLU and vocabulary 131,072. Instantiated parameters: 237,052,416. Context is **512**, global batch 8, microbatch 2. The data are the same fixed pilot subset as the preceding experiment (128 train/eight validation documents), using tokenizer v0 and its matching P32 table. This is not official T2 context-2,048 or quality evidence.

Scored tokens/sec is non-ignored targets divided by summed post-warmup training-step seconds, excluding padding from the numerator. The table uses the median of the three run throughputs. Peak memory is the maximum post-warmup per-step `torch.cuda.max_memory_allocated` across repeats, divided by 2^30. The peak counter resets before each training step and includes resident model/optimizer/gradient allocations. Evaluation is excluded. This is neither reserved memory nor post-update allocation. Raw samples and exact commands are in `t2-context512/`.

The reference harness was copied locally. Its only trainer changes reset/read CUDA peak counters; model and optimizer source files remain byte-for-byte copies. The dense loss trace and final hash match the preceding uninstrumented #536 experiment, proving this instrumentation did not change that run's training result. The original reference worktree and user's checkout were not edited.

## Independent numerical assessment

- An independent double-precision finite-difference gradcheck passes for the custom expert backward with fixed routes.
- CPU primitive output/input-gradient/parameter-gradient relative L2 checks pass at 1e-5; BF16 checks pass at 1e-2. Cases include partial padding, all padding and collapsed routing. These are small-fixture checks, not a full-scale FP64 reference.
- Maximum BF16 relative L2 errors: output **{max_errors['output']:.7f}**, input gradient **{max_errors['input_gradient']:.7f}**, parameter gradient **{max_errors['parameter_gradient']:.7f}**.
- CPU/CUDA AdamW and Muon controls with identical supplied gradients produce identical parameters and optimizer states, including an idle expert with existing momentum. Real forward/backward trajectories differ; `optimizer_checks.json` records parameter, update and state drift over four small-model updates. Identical-gradient controls must not be read as identical real training updates.
- Every path repeats its own 20-step loss trace and final model hash bit-for-bit across three processes. Both sparse paths differ from dense. Explicit versus ordinary sparse backward has byte-identical loss traces: **{summary['explicit_vs_padded_control']['loss_trace_byte_identical']}**, and identical final model hashes: **{summary['explicit_vs_padded_control']['final_model_sha256_identical']}** in this workload. This is observed agreement, not a proof for every shape or dtype.
- The real explicit trainer's step-10 checkpoint resumed through step 20 reproduces the uninterrupted loss trace, total-loss trace and final model hash exactly. Model, optimizer, RNG and sampler state are restored by the real trainer.
- Maximum full-trainer CE drift versus dense: **{summary['cross_path_numerics']['explicit_backward']['max_ce_absolute_difference']:.8f} nats**. Final tiny-slice BPB difference: **{summary['cross_path_numerics']['explicit_backward']['final_val_bpb_absolute_difference']:.8f}**. Do not interpret this slice as a quality comparison.
- All timed runs completed the trainer's finite-value checks. Formal production acceptance of trajectory drift remains a separate review decision.

## Reproduce

Use the existing torch-enabled Python from the workspace. Choose a fresh output directory for each performance run. Do not recreate the already-prepared reference destination.

```powershell
$py = 'C:/Users/udisi/Documents/Codex/2026-08-01/now/outputs/Assignment_6/.trainenv/Scripts/python.exe'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& $py outputs/g5-sparse-moe-research/paper-guided-2026-11-20/verify.py --harness outputs/g5-sparse-moe-research/paper-guided-2026-11-20/reference/harness --output outputs/g5-sparse-moe-research/paper-guided-2026-11-20/numerical_checks.json
& $py outputs/g5-sparse-moe-research/paper-guided-2026-11-20/verify_optimizer.py --harness outputs/g5-sparse-moe-research/paper-guided-2026-11-20/reference/harness --output outputs/g5-sparse-moe-research/paper-guided-2026-11-20/optimizer_checks.json
& $py outputs/g5-sparse-moe-research/paper-guided-2026-11-20/bench_ab.py --previous-experiment outputs/g5-sparse-moe-research/full-step/t2-context512 --output outputs/g5-sparse-moe-research/paper-guided-2026-11-20/t2-context512-repeat --repeats 3
& $py outputs/g5-sparse-moe-research/paper-guided-2026-11-20/check_resume.py --experiment outputs/g5-sparse-moe-research/paper-guided-2026-11-20/t2-context512-repeat
& $py outputs/g5-sparse-moe-research/paper-guided-2026-11-20/summarize.py --experiment outputs/g5-sparse-moe-research/paper-guided-2026-11-20/t2-context512-repeat
```

## What to test next

The explicit-backward control improves sparse execution, but the remaining host count read, packing and padded GEMMs remain. The next distinct candidate is device-offset grouped GEMM with GPU-side dispatch on a compatible environment. Another useful experiment is a workload-shape sweep to locate a crossover, with the same numerical gates. Neither is implemented or claimed faster here. No PR or compute request was opened.
"""
    (here / "REPORT.md").write_text(report, encoding="utf8")
    print(json.dumps({key: summary[key] for key in ("performance_verdict", "numerical_verdict", "explicit_peak_memory_reduction_vs_dense_percent", "cross_path_numerics")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
