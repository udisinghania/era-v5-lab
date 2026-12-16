# Forensic repository review — 27 Oct 2026

Snapshot: **13bd540944a58b55c936d400d70120f958a38802**, repository `https://github.com/udisinghania/ERA_V5_Architecture`. Discovery fetched the remote and queried GitHub's branches/tags/all-state PR APIs. There is **one branch, main; zero tags; zero open or closed PRs; 10 commits** at this snapshot. Teammate folders are not separate branches. New master work is on local branch `g5/master-release`; original submissions are preserved.

[Complete file inventory/review](FILE_BY_FILE.md) covers **216 tracked files**, including hidden ignore files, vendored code/licenses, reference configs, JSON/JSONL traces, HTML, the notebook and the ZIP. Every text was read; Python ASTs and JSON were parsed; binary artifacts were hashed/ZIP CRC checked rather than executed. Machine-readable detail: file_inventory.json/csv. [History](history.txt), [historical core variants](historical_core_variants.json), [API snapshot](github_metadata.json), [native reruns](native_loss_analysis.json), [adversarial probes](adversarial_probe_results.json).

No separately named `team5-week1-audited-v3_2` artifact was found. The actual Udit core matches the local audited v3-attention source by hash. `local_reference_comparison.json` lists every local file comparison; absent entries include README/AUDIT deleted in Git history and non-shipped local evidence. No absent revision is silently treated as inspected.

## Deliverable inventory

| Owner / current revision | D1 config / small | D2 | D3 | D4 |
|---|---|---|---|---|
| Udit /71ec8b6 core | configs/config_v0.yaml; tiny_moe.yaml | check_config.py + source_audit.py + schema/pending JSON | train.py + model.py + optimizers.py + input_utils.py + vendored KE;8 test modules | experiments/plan_v0.md; harness/metrics_contract_g8.md |
| Deepjyoti Saha /9367082 | config_v0.yaml; tiny_dense, tiny_moe, tiny_moe_g6; side LR/mix YAMLs | check_config.py + configlib.py | train/model/data/tokenizer/determinism/build_sample/seed_test; vendored KE and alternate tokenizer | no standalone plan_v0.md; README EXP references and metric table |
| Revant Gupta /9aa4fcf | config_v0.yaml; standalone config_small.yaml;12 small layout/shape overrides | check_config.py + config.py | train/model/optim/parallel/data/tok/prepare_data/compare_runs; DP/TP/PP/ZeRO-1 and stored matrix/sweeps | experiments/plan_v0.md; in-code SCHEMA + emitted metrics_schema.json; review/REVIEW.md |
| Shivanshu Thapliyal (shivman) /13bd540 | config_v0.yaml settings-list; small/tiny_moe.yaml overrides-list | check_config.py (structured source metadata, two relations) | compact train.py; external KE package; synthetic64-token byte vocabulary | plan_v0.md with3 smoke gates; six scalar names |

Paths are rooted under each contributor folder. Every config override and code file is individually enumerated in FILE_BY_FILE.md, not silently collapsed into four files.

## Scores (engineering readiness, not model quality)

0=absent,1=major blockers,2=partial,3=usable with fixes,4=strong with bounded gaps,5=strongest reviewed artifact for this criterion. These are transparent reviewer judgments, not measured scientific rankings.

| Implementation | D1 | D2 | D3 | D4 | Main reason |
|---|---:|---:|---:|---:|---|
| Udit current / local actual v3 |4|4|4|3|Broad tested backbone and exact-byte inputs; default checker fails35 pending fields; tokenizer/out flags required; broad plan arms need decomposition |
| Deepjyoti current |2|2|3|1|Strong selected-slot MoE/sequence aux and seed driver; explicit V4 production defaults, alternate7,911-token tokenizer, hardcoded source labels, missing sample and no invariant checker |
| Revant current |3|3|4|5|Most developed distributed/research protocol and honest review; source tags differ from literal #source policy, some unread settings, quote-source parser hole, external data/tokenizer/KE prerequisites |
| Shivanshu current |2|2|2|2|Small readable CPU fixture and open-size CLI; metadata sources instead of inline comments, synthetic vocab, limited invariants, no deterministic-algorithm guard/real evaluation/checkpoints |
| Shivanshu initial395abee |2|1|1|2|Later13bd540 specifically repairs head/top-k usage, actual MTP head and changing batches; do not judge the final code by old defects |
| Revant initiale1bedd9 |2|2|3|0|Useful layout harness and evidence; current9aa4fcf adds standalone small config, plan, corrected BPB/EMA/review fixes and balancing-off repeat |
| Udit71ec8b6 upload vs currentmain |4|4|4|3|Core unchanged; later70098c7/2226928 remove AUDIT/README, reducing documentation availability |

## A/B — Source policy, open values and validators

| Criterion | Udit | Deepjyoti | Revant | Shivanshu |
|---|---|---|---|---|
| Literal inline #source |201/201 AST setting units|85/85; numeric provenance includes forbidden V4|0/103 under literal policy; meaningful tagged comments are a different convention|0 literal;19 logical entries carry structured source fields |
| Production no-flags checker |exit1,35 missing values|exit0 with WAITING open strings|exit0 with explicit open keys|exit0 with open:true metadata |
| Tiny/small checker |0 errors|0 errors|0 errors|0 errors |
| Math invariants |Broad geometry, RoPE, top-k/groups, curricula, precision/eps, KE adapters, ZeRO pinning|Mostly value/source presence; no geometry/math guards|GQA/divisibility, layout products, stages/weights and runtime limits; fewer KE/MLA/XAI/epsilon checks|Head divisibility and top-k only |
| Parser |YAML AST value spans; rejects quoted fake sources/duplicates|Line parser plus safe_load; limited YAML subset, no inheritance-cycle guard|YAML node spans for paths, but source extracted by raw string split; quoted tag can spoof|safe_load structured lists; merge collapses duplicate logical keys |
| Scope |4D/ZeRO3 are contracts, not runtime|Production parallel fields mostly declarative|Actual DP/TP/PP/ZeRO1 with explicit combinations; no EP/CP runtime|Single process only |

**Four newly reproduced acceptance holes** (see adversarial_probe_results.json): Shivanshu accepts duplicate logical setting entries after merge; Deepjyoti accepts invalid3-query/2-KV geometry; Revant accepts `project: "era # [ours] fake"` without a real comment; Udit allow-open mode accepts invalid padded vocabulary while sizes remain pending. Master regressions cover these classes and do not treat pending dimensions as permission to waive unrelated invariants.

## C — Runtime evidence and numerical scope

Native rerun context: Windows, torch2.5.1, local RTX3070 Laptop GPU8GiB. OMP/MKL threads1 and CUBLAS_WORKSPACE_CONFIG were set for all audit subprocesses; external KE import was supplied from the identical vendored package via PYTHONPATH where needed. This context is explicitly broader than each original script's own environment guards.

| Owner | CPU pair | CUDA pair | Strictly decreasing every step? | Scope |
|---|---|---|---|---|
| Udit |30-step full-precision CE/trace identical|30-step identical|Yes, both|Original controlled fixture; real pinned Brahmic asset supplied externally |
| Deepjyoti |6-step identical|6-step identical|Yes for these probes|Adapted synthetic source arrays because original sample absent; original alternate tokenizer retained; not a full30-step or real-data result |
| Revant |6-step identical|Not executable locally: Windows build lacks NCCL|No for CPU probe|Adapted prepared streams and real Brahmic artifact; original Linux/T4 layout evidence retained, not independently rerun here |
| Shivanshu |40-step identical|40-step identical|No, though endpoint loss falls strongly|Original arithmetic stream and64-token synthetic vocab; JSONL full-precision CE also compared, not just8-decimal trace |

CPU vs CUDA need not be bitwise equal. Same-environment repeatability does not establish correctness, quality or cross-layout identity. Master requires all30 fixture steps to decrease and tests exact resume/XAI state. Native source/header/doc claims were never substituted for actual rerun results.

Udit provides the broadest detached/RNG-isolated telemetry, full checkpoint state and exact-byte BPB. Deepjyoti supplies a clean per-(token,choice) slot write and sequence-aux implementation but its sample builder uses uint16 (incompatible with131K IDs), tokenizer/sources are hardcoded and production config explicitly references V4. Revant's strengths are matched-layout batches, distributed gradient clipping, intervention/mass/entropy telemetry, safe per-rank checkpoint directories and paired research protocol; its loss field excludes the explicit auxiliary-gradient injection, unlike a canonical full training objective. Shivanshu's fixture is clearest to read but its loss field logs NTP while optimizing NTP+MTP, and it lacks held-out PPL/BPB/XAI/checkpoint gates.

## D — Experiment/metric conclusions

Revant's plan wins on noise floor, paired seeds, matched-active expert capacity, stated implementation prerequisites, actual versus estimated timing, hardware calibration and refusing to rank one-seed tiny BPB differences. Its own review identifies historical BPB denominator differences: do not pool those values with corrected current BPB. Udit adds the strongest operational, attention/KV, muP-transfer, curriculum and XAI arms. Deepjyoti adds concrete MTP/sequence-router/dense-prefix ideas; Shivanshu adds compact seed/data/head wiring checks. Master deduplicates these into41 arms with exact G8 names, quantitative bars, provisional GPU-h and READY/BLOCKED status.

Global BPB is NLL sum / byte sum; it is not an equal-source arithmetic BPB average merely because each source contributes the same number of windows. Master reports separate macro BPB, fixed seed-independent held-out slice coverage, explicit per-step unused experts versus sustained collapse, and warmed-up EMA warnings. External G8 sink/calibration, G4 KE2 and production sizes remain external gates.

## Historical and artifact caveats

All53 historical core-file/commit records are in historical_core_variants.json; identical hashes are not counted as new implementations. Revant's older plan-review issue text can describe bugs fixed at9aa4fcf (aux=0 crash, pipeline shape-inference load, BPB and EMA behavior); current files were inspected before assigning a live defect. Udit's committed notebook/ZIP are separate Kaggle artifacts, not the source tree of the audited single-process harness. The addon ZIP contains helper/config/notebook material, not the complete original99.1M DDP training bundle. The tracked CPython3.14 .pyc is not a portable source dependency and is excluded from the master.

Detailed synthesis and per-module credits: [SYNTHESIS](../../teams/05-architecture/SYNTHESIS.md), [CONTRIBUTORS](../../teams/05-architecture/CONTRIBUTORS.md). Final executed master gates are reported separately in teams/05-architecture/evidence/verification.json and VERIFICATION.md.


## Detailed capability comparison (current implementations)

Y=implemented in source; C=contract/declared/unused or pending; N=absent. Recorded GPU evidence is distinct from newly rerun results.

| Feature | Udit | Deepjyoti | Revant | Shivanshu |
|---|---|---|---|---|
| Real Brahmic131K executable input |Y, external asset needed in original|N in shipped tiny path: session2 tokenizer|Y, external asset/cache dependency|N:64 synthetic IDs |
| Kronecker reference input |Y,vendored|Y,vendored fallback|Y,external import|Y,external import |
| Delivered G4 KE2 |C|C|C|C |
| Shared experts / initial dense layers |Y/Y|Y/Y|Y/N (plan item)|N/N |
| Batch-wide detached selection bias |Y, once per update|Y, CPU counts across microbatches|Y, DP-reduced counts|N |
| Sequence auxiliary balance |N originally, added in master|Y|Y|N |
| Router z-loss vs output z-loss |Y/Y|N/Y|N/Y|N/N |
| GQA / MLA / hybrid-window / differential |Y/Y/Y/Y|Y/N/N/N|Y/N/N/N|MHA only |
| Decoupled QK/V widths / KV cache API |Y/Y|N/N|N/N|N/N |
| QK normalization |Y|N|Y|N |
| RoPE scaling / YaRN |linear/YARN absent|theta only; long-context declarations|theta only; NoPE planned|N/N |
| Explicit padding/router exclusion |Y|N, unpadded windows assumed|N, unpadded windows assumed|N, synthetic no padding |
| muP transfer hooks |Y, not empirically certified|N|N|N |
| Muon+AdamW algorithm/role coverage |Y|AdamW only|Y, plus DTensor/3D variants; selector ignored|AdamW only |
| WSD / smooth curriculum |Y/Y|Y(linear)/N|Y(linear)/N|N/N |
| 4D/ZeRO3 contracts vs actual layouts |4D/ZeRO3 C; single process runtime|parallel schema C|actual DP/TP/PP/ZeRO1; EP/CP N|single process |
| Native heldout PPL / BPB |Y/Y|PPL not emitted / BPB approximate-token bytes|PPL not emitted / corrected current BPB|N/N |
| Router entropy/intervention/mass |Utilization yes; latter two added in master|load extrema only|Y/Y/Y|N/N/N |
| Residual cosine / attention entropy / Lens / SAE |Y/Y/Y/Y|N/N/N/N|N/N/N/N|N/N/N/N |
| Full sampler+RNG+monitor resume state |Sampler/RNG yes; monitor added in master|No checkpoints|Per-rank model/optim/monitor; stateless step batches; no full RNG payload|No checkpoints |
| Automated tests in repository |8 modules|seed_test driver, no unittest suite|comparison/injection tools, no unittest suite|recorded diff, no unittest suite |

A source declaration is not proof of execution. Deepjyoti's production bf16/parallel/long-context fields are not an implemented precision/runtime path; Revant explicitly marks many unread keys. Master does not advertise those as working knobs. All current G4 contracts still require actual delivery.
