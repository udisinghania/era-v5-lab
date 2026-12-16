# G5 Architecture — unified master release

This is the synthesized Week-1 handover, with source-specific credits in [CONTRIBUTORS.md](CONTRIBUTORS.md), decisions in [SYNTHESIS.md](SYNTHESIS.md), and the repository-wide inventory/comparative audit in [audit](../../audit/g5-master-2026-10-27/README.md). Original teammate folders are preserved. Snapshot: main at 13bd540944a58b55c936d400d70120f958a38802.

## Run from repository root

Config-only checking needs **PyYAML**. The harness needs torch>=2.5, numpy and tokenizers (requirements.txt). Keep an already working CUDA/PyTorch installation. The actual pinned Brahmic tokenizer and Apache-licensed Kronecker reference are bundled; there is no automatic download or external tokenizer path requirement.

```bash
# G7: source/schema handover. Prints WAITING sizes and ends with 0 errors.
python teams/05-architecture/harness/check_config.py teams/05-architecture/configs/config_v0.yaml

# G6: concrete, executable tiny model. Ends with 0 errors.
python teams/05-architecture/harness/check_config.py teams/05-architecture/configs/config_v0.yaml \
  --override teams/05-architecture/configs/tiny_moe.yaml --require-executable

# Strict production dimensions: intentionally fails until actual TSAI/G4 resolution.
python teams/05-architecture/harness/check_config.py teams/05-architecture/configs/config_v0.yaml --strict

# No extra model/data/tokenizer flags required for the CPU fixture.
python teams/05-architecture/harness/train.py --seed 1234
# Default outputs: teams/05-architecture/runs/seed1234_run001, then run002, etc.
```

Default-zero validation with WAITING does **not** certify runnable production. Only declared sourced null sizes are pending; missing source/value on any other setting and known invalid invariants fail. The Python load_config API is strict by default. Production architecture/precision/parallelism choices remain pending real provider/hardware approval.

## Saturday verification

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=1234
python -m unittest discover -s teams/05-architecture/tests -v
python teams/05-architecture/harness/train.py --seed 1234 --device cpu --out run1
python teams/05-architecture/harness/train.py --seed 1234 --device cpu --out run2
cp run1/loss.txt run1.log
cp run2/loss.txt run2.log
diff -u run1.log run2.log
diff -u run1/total_loss.txt run2/total_loss.txt
python teams/05-architecture/harness/verify_runs.py run1 run2

# Fresh-process driver also supports --device cuda and a different-seed negative control.
python teams/05-architecture/harness/seed_test.py --device cuda --out evidence/cuda_seed --negative-control

# Preserve schedule length; --stop-after stops execution, not the 30-step schedule.
python teams/05-architecture/harness/train.py --seed 1234 --out paused --stop-after 15
python teams/05-architecture/harness/train.py --seed 1234 --out resumed --resume paused/checkpoint.pt
diff -u run1/loss.txt resumed/loss.txt
```

Use new output directories. Pair comparisons require identical device, software, code, config, data and tokenizer; CPU and CUDA need not match one another bitwise. Numerical traces, model hashes, sampled batches and deterministic monitor state must match; timings/current memory observations may differ. The test suite exercises XAI on/off isolation, resume, injected faults and source-validation adversaries. See evidence/verification.json and VERIFICATION.md for newly executed results/terminal output.

## What was synthesized

- Udit's broad 201-setting source-audited reference, mathematical validation, universal attention/KV, KE2 adapter, WSD/token budgets, checkpoints, real-data input and RNG-isolated XAI/SAE.
- Explicit WAITING/zero-friction handover behavior motivated by Deepjyoti, Revant and Shivanshu, while retaining strict executable/size checks and fixing known partial-mode holes.
- Deepjyoti's unique-slot expert dispatch and sequence-wise balancing, extended for padding, finite capacity, latent projections and empty expert gradients. Optional configs: tiny_moe_slot.yaml and tiny_moe_sequence_aux.yaml. Default dense_reference preserves the tested baseline; a reference slot path is not an optimized grouped-GEMM kernel.
- Revant's score entropy, selected mass, selection intervention, max attention logits, warm-started monitor, per-slice/fixed evaluation design and careful paired/noise-floor experiment methodology. The stable trainer uses explicit auxiliary losses rather than hidden autograd injection.
- Agreed six G8 aliases (loss, loss_ntp, loss_mtp, lr, tokens_per_second, gpu_alloc_gb), an exact hex trace companion, fresh-process seed driver and negative control inspired by Deepjyoti/Shivanshu.

235 base leaf settings are in schema_fields.json, with sourced mapping headers too. Every optional key is implemented, rejected when unsupported, or explicitly labeled a non-executable distributed/production contract. See CAPABILITIES.md. The 42-arm plan is a preregistered backlog with numeric pass bars and provisional GPU-hour allocations; it requires TSAI approval and timing calibration.

## Real data and G8

```bash
python teams/05-architecture/harness/train.py --device cuda --seed 1234 \
  --override teams/05-architecture/configs/research_moe.yaml \
  --data-path /absolute/train.jsonl --validation-data-path /absolute/validation.jsonl --out proxy_run
```

Research profile refuses the synthetic verification fixture. JSONL/TXT, pinned uint32 BIN and safe PT inputs are supported. Keep train/validation separate. Fixed evaluation windows are independent of seed and cover available slices round-robin. Global BPB is ratio-of-sums (byte-weighted); macro BPB is a separate arithmetic slice mean. Scored structural EOS/BOS/PAD policy is documented in the metrics contract. Current valid-token trimming does not guarantee each corpus tail is covered exactly once per epoch.

G8: [metrics_contract_g8.md](harness/metrics_contract_g8.md) defines names, formulas, units, aliases, cadence, nested structures and fatal versus provisional warning events. Give sample metrics.jsonl from evidence. Basic native diagnostics are implemented; calibrated temporal alarms, G8 external sink, G4 KE2, TSAI sizes/approval and G6 correctness/performance integration remain dependencies.

No production quality, certified muP transfer, trained SAE semantics, fused kernel speed, ZeRO-3/EP runtime, YaRN or reversible-layer implementation is claimed. Revant's original DP/TP/PP/ZeRO-1 implementation/evidence remains separately available at revantg/. It is not silently advertised as a tested merged backend. Historical BPB from different denominators is not pooled with new metrics.


Reversibility contract update (27 Oct): see REVERSIBILITY.md. Midpoint is represented as the instructor-accepted target, disabled in execution pending approved equations/inverse/backward. This adds12 sourced settings and the blocked REV-1 experiment; it is not an implementation of reversible training. Verification provenance before and after this additive update is explicitly separated.

## Final pre-handover audit (27 Oct)

See SIGNOFF_AUDIT.md for scope and limitations, CONFIG_SETTING_LEDGER.md for every sourced setting, and evidence/signoff/verification.json for current-source test proof. Base config is a handover contract; tiny is the executable FP32 reference.
