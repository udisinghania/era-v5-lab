from pathlib import Path
import json,collections,math
r=Path('outputs/team5-master-review');a=r/'audit/g5-master-2026-10-27';master=r/'teams/05-architecture'
coverage=json.loads((a/'source_coverage.json').read_text());native=json.loads((a/'native_loss_analysis.json').read_text())
summary='''# Forensic repository review — 27 Oct 2026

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
'''
(a/'README.md').write_text(summary,encoding='utf8')
# Every file gets its own row; detailed AST/import/hash info is in JSON.
manual={
 'harness/check_config.py':'Validator reviewed and executed on production/small configs; see comparative/adversarial results.',
 'Udit/harness/check_config.py':'Strong invariant base; strict default rejects35 open sizes; reproduced pending-mode padding hole fixed in master.',
 'Udit/harness/model.py':'Broad reference attention/KE/capacity/XAI; copied as backbone; compact variants are not fused/certified full-paper implementations.',
 'Udit/harness/train.py':'Exact target budget and full resume state; mandatory tokenizer/out and broad mutable-tree hashing hardened in master.',
 'Udit/harness/input_utils.py':'Pinned uint32/safe PT and exact ByteLevel bytes; token-budget truncation is not exact epoch coverage.',
 'Udit/harness/optimizers.py':'Four semantic roles and two optimizers; reference Muon is an explicit variant, not a cross-version optimizer-equivalence claim.',
 'deepjyotisaha/harness/configlib.py':'Convenient relative-path inheritance/side files; fixed YAML subset, no cycle guard, overrides can hide source problems; explicit V4 provenance.',
 'deepjyotisaha/harness/model.py':'Adopt selected-slot dispatch and sequence auxiliary idea; original includes shared experts/dense prefix/MTP; alternate tokenizer and no mask-aware source path.',
 'deepjyotisaha/harness/build_sample.py':'Original raw inputs absent; uint16 token arrays cannot represent full131K vocabulary; hardcoded language/source names not adopted.',
 'deepjyotisaha/harness/tokenizer.py':'Session-2 Metaspace adapter and naive byte-length calculation; not the pinned Brahmic exact-byte path.',
 'deepjyotisaha/harness/data.py':'Isolated seeded train/val generators; four fixed semantic sources and random stream windows; original sample absent.',
 'deepjyotisaha/harness/seed_test.py':'Adopt fresh-process and negative-control/hex fidelity ideas; native gate checks windowed decline, not each individual step.',
 'deepjyotisaha/configs/config_v0.yaml':'85 literal sourced setting units; explicit V4 production/architecture values quarantined; open string format differs from master.',
 'revantg/harness/check_config.py':'Native tagged-comment/parser and layout checker; quoted fake tag accepted; tags are not literal #source.',
 'revantg/harness/config.py':'Readable deep extends/--set mechanism; no inheritance-cycle/strict duplicate guard; derived fields sensible.',
 'revantg/harness/data.py':'Good layout-independent global batches; fixed4 windows/source and seed-dependent val selection; round-robin seed-independent master fixes selection.',
 'revantg/harness/tok.py':'Concurrent atomic byte-cache write; cache beside tokenizer can fail read-only inputs; per-token decode replacement is not exact raw ByteLevel bytes.',
 'revantg/harness/model.py':'Strong router diagnostic ideas adopted; guarded index_add path and hidden aux-gradient injection not copied; keep originals for layout experiments.',
 'revantg/harness/optim.py':'DTensor/stacked-expert Muon and ZeRO1 ownership are useful; matrices_2d config selector is not actually read; master uses working algorithm switch.',
 'revantg/harness/parallel.py':'Unique actual DP/TP/PP mesh, shard-aware clipping and pipeline research; no merged runtime certification on this Windows/one-GPU host.',
 'revantg/harness/train.py':'Best runtime monitoring/layout checkpoint concepts; source metadata, immutable config and exact loss-objective accounting hardened in master.',
 'revantg/harness/compare_runs.py':'Useful exact aligned-suffix and approximate comparisons; hardcoded ln131072 gate can reject valid alternate vocabularies; master reads config and whole trace.',
 'revantg/experiments/plan_v0.md':'Primary research-plan source: paired seeds/noise/cost/blocked-arm accounting; corrected BPB caveat retained.',
 'revantg/review/REVIEW.md':'Useful independent review artifact; several old findings are fixed at9aa4fcf, so not all are live defects.',
 'shivman/harness/check_config.py':'Clean open-size CLI and two invariants; structured sources, arbitrary open flags and merge dedup acceptance hole.',
 'shivman/harness/train.py':'Compact readable MHA/top-k/MTP stream; latest fixes head/top-k usage. Synthetic64 vocabulary, no deterministic-algorithm guard or complete metric/state checks.',
 'shivman/configs/config_v0.yaml':'19 logical structured setting entries with source metadata; does not satisfy literal inline-source syntax.',
 'shivman/experiments/plan_v0.md':'Three numeric smoke gates, not a complete design-ablation plan; CPU vs GPU-hour wording ambiguous.',
}
items=json.loads((a/'file_inventory.json').read_text())
lines=['# File-by-file review','', '| File | Role | Review finding / disposition |','|---|---|---|']
for item in items:
 name=item['path'];note=manual.get(name)
 if note is None:
  if '/evidence/' in name or '/results/' in name:
   note='Recorded artifact parsed/hashed; not substituted for new master execution. '+('JSON records: '+str(item.get('json_records'))+'.' if item.get('json_records') else '')
   if 'R5/' in name:note+=' Controlled injected-NaN experiment; failure is expected evidence.'
  elif name.endswith('.ipynb'):note=f"Notebook parsed: {item.get('notebook_cells')} cells, {item.get('notebook_output_blocks')} output blocks, {item.get('notebook_error_blocks')} error blocks; executed code may depend on attached Kaggle bundle."
  elif name.endswith('.zip'):note=f"ZIP CRC checked, {len(item.get('archive_entries',[]))} entries inventoried; not treated as source equivalence."
  elif '/configs/' in name:note='Individual config/override read; inheritance, source convention and runtime shape are covered by owner audit. No production defaults adopted merely because a reference model uses them.'
  elif '/vendor/' in name or '/third_party/' in name:note='Vendored dependency/provenance/license read; retain attribution; no authored-team ownership claim.'
  elif '/references/' in name:note='External model reference JSON read; architecture inspiration only, not independent verification or capstone ground truth.'
  elif name.endswith('.pyc'):note='Tracked generated CPython-version-specific bytecode; hashed, not executed or adopted.'
  elif name.endswith('.py'):note='Source parsed/read; functions: '+', '.join(item.get('definitions',[])[:12])+'. Scope retained in original folder unless CONTRIBUTORS explicitly credits an adaptation.'
  elif name.endswith('.html'):note='Presentation/dashboard artifact read; not runtime or correctness proof.'
  else:note='Documentation/license/ignore rules read; current instructions interpreted in context, not executed as external commands.'
 lines.append('| `'+name+'` | '+item['role']+' | '+note.replace('|','/')+' |')
(a/'FILE_BY_FILE.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print('Audit report and',len(items),'individual file reviews written')
