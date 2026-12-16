# G5: clarify weighted MTP objective and document seed-match reproduction

The accepted smoke harness optimizes NTP + MTP, while config_v0 describes NTP-only training. Make the existing MTP weight explicit (default 1.0), add loss_total, and keep loss as the historical NTP alias so existing consumers retain their meaning. Add validation/tests and the requested two-launch loss-file comparison command.

## Reviewer comment coverage

- Note 1: addressed with loss.mtp_weight, corrected objective metadata and explicit total logging.
- Note 2: intentionally deferred as requested. Dense all-expert execution remains the accepted tiny reference; efficient dispatch needs a separate G6-coordinated correctness/performance change.
- Note 3: addressed with the one-line seed-match command in plan_v0.md.

Week 2's real tokenizer/byte table, held-out set/BPB and attention note remain separate assigned deliverables. This PR does not claim to close those gaps.

## Validation

- Base and tiny checker: 0 errors.
- Six objective/gradient/configuration/metric tests pass.
- Two 40-step CPU runs have identical stored NTP traces.
- Default weight 1.0 reproduces the unmodified baseline trace.
- NTP 4.31079626 -> 0.44367066; no nonfinite logged loss values.

CPU PyTorch 2.5.1, single-thread settings; the existing audited Kronecker vendor was supplied through PYTHONPATH. This does not certify dependency installation or CUDA. Evidence is from the inspected snapshot de2914755709abcd685fab28aab029ae0a07cfc7; recheck on the PR base. Tests compare stored eight-decimal traces, not full model-state identity.

No architecture, production size, fixture, seed or optimizer changes. Team review requested before merging.
