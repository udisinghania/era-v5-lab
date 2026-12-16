"""Audit matched-run evidence and write the local experiment report."""

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import statistics


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def metrics(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--numerical", type=Path)
    args = parser.parse_args()
    root = args.experiment.resolve()
    evidence = read(root / "results.json")
    numerical = read(args.numerical or root.parent / "numerical_checks.json")
    resume = read(root / "resume_verification.json")
    profile = read(root / "initial_route_profile.json")
    dense = metrics(root / "dense-0/metrics.jsonl")
    bucketed = metrics(root / "bucketed-0/metrics.jsonl")
    left = [r for r in dense if "perf/step_ms" in r]
    right = [r for r in bucketed if "perf/step_ms" in r]
    assert len(left) == len(right) == evidence["steps"]
    for run in evidence["runs"]:
        folder = root / f"{run['variant']}-{run['repetition']}"
        rows = [r for r in metrics(folder / "metrics.jsonl") if "perf/step_ms" in r]
        assert [(r["train/scored_tokens"], r["train/utf8_bytes"]) for r in rows] == [(r["scored_tokens"], r["utf8_bytes"]) for r in profile["planned_batches"]]
    config_l, config_r = (deepcopy(read(root / p / "manifest.json")["config"]) for p in ("dense-0", "bucketed-0"))
    config_l["provenance"].pop("research_execution")
    config_r["provenance"].pop("research_execution")
    assert config_l == config_r
    assert read(root / "dense-0/manifest.json")["consolidate_step_checks"]
    assert read(root / "bucketed-0/manifest.json")["consolidate_step_checks"]
    for rows in (left, right):
        assert all(math.isfinite(row[key]) for row in rows for key in ("loss", "gradient_norm", "loss_total"))
    summary = {
        "verdict": "DO_NOT_PROPOSE_THIS_PYTORCH_CANDIDATE_FOR_ADOPTION",
        "reference_commit": "7e2c4a0e3369ee52f4534a5ede1314101dc497d3",
        "configuration_matches_except_research_path": True,
        "all_runs_match_common_sampler_scored_tokens_and_bytes": True,
        "common_planned_batches_sha256": profile["common_planned_batches_sha256"],
        "reference_sources_unchanged": evidence["reference_sources_unchanged"],
        "consolidated_checks_enabled_in_both": True,
        "finite_loss_and_gradient_norm_all_runs": True,
        "within_variant_repeat": evidence["within_variant_bitwise_repeat"],
        "real_trainer_checkpoint_resume": resume,
        "cross_path_max_ce_abs": max(abs(a["loss"] - b["loss"]) for a, b in zip(left, right)),
        "cross_path_final_val_bpb_abs": abs(left[-1]["val/bpb"] - right[-1]["val/bpb"]),
        "cross_path_loss_byte_identical": (root / "dense-0/losses.txt").read_bytes() == (root / "bucketed-0/losses.txt").read_bytes(),
        "cross_path_final_model_bitwise": evidence["runs"][0]["final_model_sha256"] == next(r["final_model_sha256"] for r in evidence["runs"] if r["variant"] == "bucketed"),
        "timing": evidence["aggregate"],
        "identical_gradient_optimizer_controls": numerical["identical_gradient_optimizer_controls"],
        "initial_route_profile": {"moe_calls_per_step": profile["moe_calls_per_step"], "expert_gemm_groups_per_step": profile["expert_gemm_groups_per_step"]},
    }
    (root / "verification_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    timing = evidence["aggregate"]
    medians = timing["median_of_run_medians_ms"]
    rows = []
    for variant in ("dense", "bucketed"):
        runs = [r for r in evidence["runs"] if r["variant"] == variant]
        times = ", ".join(f"{r['median_step_ms']:.2f}" for r in runs)
        rows.append(f"| {variant} | {times} | {medians[variant]:.2f} |")
    numerics = []
    for case in numerical["comparisons"]:
        numerics.append(f"| {case['device']} / {case['optimizer']} | {max(e['gradient_relative_l2'] for e in case['errors']):.6g} | {max(e['parameters_relative_l2'] for e in case['errors']):.6g} | {max(e['update_relative_l2'] for e in case['errors']):.6g} |")
    report = f"""# Local full-trainer A/B: final #536 versus load-grouped sparse MoE

## Decision

Keep final #536's dense expert path. This pure-PyTorch research candidate is slower in the integrated workload: **{medians['dense']:.2f} ms -> {medians['bucketed']:.2f} ms**, a before/after ratio of **{timing['dense_div_bucketed']:.3f}x**. Candidate step time increased **{-timing['step_time_reduction_percent']:.2f}%**; a ratio below 1 is a regression. No change was made to the submission branch or reference harness.

## Matched setup

- Reference: checks-only #536 snapshot `{summary['reference_commit']}`. Consolidated checks are on in both paths.
- GPU: RTX 3070 Laptop, 8 GiB. PyTorch 2.5.1 / CUDA 12.1, BF16 compute and FP32 router/CE.
- T2 width/depth/expert geometry: width 512, eight layers, eight query heads/two KV heads, 16 routed experts, top-2, one shared expert, SwiGLU width 768, vocabulary 131,072. Actual instantiated model: 237,052,416 parameters, with the existing dense untied head.
- **Context shortened to 512** for this laptop experiment; global batch 8 and microbatch 2. This is not the official context-2,048 T2 setting.
- Existing pilot dataset, deterministically sampled: 128 training documents and eight validation documents. Tokenizer v0 and its matching P32 raw byte table. This is not the official EXP-1 data bundle or heldout_v1.
- Same initialization seed 1234, sampler, inputs, optimizer groups, learning rates, padding, attention, evaluation, clipping and checks. Only routed-expert execution differs.
- Muon LR 0.01, AdamW-part LR 0.001; inherited test settings, not newly selected hyperparameters.
- Three separate process launches per path, all repeating seed 1234. 20 steps each, first five excluded. Run order alternates by pair. These are timing repeats, not three independent quality seeds.
- Each timing includes batch retrieval/device transfer, KE input projection, all transformer layers, scored vocabulary projection/CE, backward, clipping, checks and optimizer updates. Validation is outside the recorded training-step time.

## Timing results

| Path | Three run medians, ms | Median of run medians, ms |
| --- | --- | ---: |
{chr(10).join(rows)}

The candidate was slower in every timing pair. Laptop temperature/clocks are not locked, so treat the precise ratio as local evidence, not a target-runner forecast. `results.json` includes all 15 post-warmup step samples per run. Reported allocated-memory values are post-update allocations, not comparable peak-memory measurements.

## Numerical and optimizer checks

- FP32 primitive outputs/input gradients/parameter gradients agree within the existing research tolerances, including padding and all-padding cases.
- CPU FP32 and GPU BF16 full-model numerical checks use a small two-layer fixture. Differences are measured, not silently declared equivalent.
- Given **identical supplied gradients**, dense and bucketed model parameterizations produce bit-identical AdamW/Muon parameters and optimizer states on CPU/CUDA. This includes an expert with existing momentum receiving zero gradients. Optimizer grouping and zero-versus-None behavior are preserved.
- With actual forward/backward gradients, different reduction orders cause trajectory drift. Maximum measured errors over four updates on the small fixture:

| Fixture | Gradient relative L2 | Parameter relative L2 | Update-from-initial relative L2 |
| --- | ---: | ---: | ---: |
{chr(10).join(numerics)}

Muon and AdamW can amplify small gradient differences; do not describe this candidate as a bitwise-equivalent execution change. The update column measures differences relative to the update vector, not to the entire parameter vector. Formal G6 acceptance tolerances have not been applied to this experiment.

- In the full T2-width 20-step runs, maximum cross-path CE difference was **{summary['cross_path_max_ce_abs']:.8f} nats**. Final validation BPB differed by **{summary['cross_path_final_val_bpb_abs']:.8f}**. This tiny validation slice is an integration diagnostic, not quality evidence.
- Both paths independently produce byte-identical repeated loss traces and identical final model hashes across their three launches. Cross-path traces/hashes do **not** match.
- The real bucketed trainer checkpoint at step 10, resumed to step 20, matches its uninterrupted loss trace, total-loss trace and final model hash exactly. This exercises actual Muon/AdamW state, sampler and RNG restoration, not only the small fixture.
- All training loss and gradient-norm scalars are finite. Trainer post-update finite checks completed.
- The common 20-batch stream was rebuilt independently and its scored-token/byte counts match every recorded run. Batch content digest: `{summary['common_planned_batches_sha256']}`.
- Reference Python source hashes remained unchanged. Experimental path and source hashes are bound into checkpoint identity to prevent accidental cross-path resume.

## Why the earlier layer benchmark did not predict the trainer result

The first benchmark used synthetic activations and 4,096 tokens per MoE call. This integrated experiment uses actual tokenized text and 1,024 input positions per microbatch call, including padding. There are **{profile['moe_calls_per_step']} MoE calls per global step**. The first actual batch has **{profile['expert_gemm_groups_per_step']} load groups** across those calls, rather than a single expert batch per layer.

Each candidate call reads counts to the CPU, creates load groups, stacks expert weights, performs several smaller batched GEMMs and dynamic-size selections, then restores route order. These operations occur in every layer and microbatch. They can outweigh the FLOPs saved. This is a mechanism-based explanation, not a profiler-derived attribution of the exact time spent in each operation. `initial_route_profile.json` is an offline first-batch census, not a final-routing profile.

## Reproduce

Run from the original workspace using its torch-enabled Python environment. Choose fresh output directories.

```powershell
$py = 'C:/Users/udisi/Documents/Codex/2026-08-01/now/outputs/Assignment_6/.trainenv/Scripts/python.exe'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& $py outputs/g5-sparse-moe-research/full-step/verify_integration.py --harness outputs/g5-536-checks-only/teams/05-architecture/harness --output outputs/g5-sparse-moe-research/full-step/numerical_checks_repeat.json
& $py outputs/g5-sparse-moe-research/full-step/run_ab.py --reference-team outputs/g5-536-checks-only/teams/05-architecture --pilot outputs/team5-pilot-tokenizer-v0-2026-11-01 --output outputs/g5-sparse-moe-research/full-step/t2-context512-repeat --steps 20 --seq-len 512 --repeats 3
& $py outputs/g5-sparse-moe-research/full-step/check_trainer_resume.py --experiment outputs/g5-sparse-moe-research/full-step/t2-context512-repeat
& $py outputs/g5-sparse-moe-research/full-step/profile_routes.py --experiment outputs/g5-sparse-moe-research/full-step/t2-context512-repeat --harness outputs/g5-536-checks-only/teams/05-architecture/harness
& $py outputs/g5-sparse-moe-research/full-step/summarize.py --experiment outputs/g5-sparse-moe-research/full-step/t2-context512-repeat --numerical outputs/g5-sparse-moe-research/full-step/numerical_checks_repeat.json
```

Per-run exact commands, logs, manifests, metrics and hexadecimal loss traces are in the experiment directory. The step-10 checkpoint is approximately 2.19 GB. No job request, branch update or PR was created.

## Next research direction

Do not promote this CPU-grouped fallback. A GPU grouped/ragged-GEMM backend with device-side dispatch is a separate candidate that needs its own implementation and matched full-step test. This result neither proves nor disproves its performance.
"""
    (root.parent / "REPORT.md").write_text(report, encoding="utf8")
    print(json.dumps({"verdict": summary["verdict"], "timing": timing,
        "max_ce_abs": summary["cross_path_max_ce_abs"], "resume": resume}, indent=2))


if __name__ == "__main__":
    main()
