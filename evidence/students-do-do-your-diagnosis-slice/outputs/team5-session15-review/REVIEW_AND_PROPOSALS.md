# Session15 review and proposed next architecture experiments

Read all49 PDF pages of C:/Users/udisi/Downloads/session15.pdf (actual filename contains a space: session 15.pdf). Key decision/metric tables were rendered for visual verification. Some embedded widgets/tables are clipped in the export; no interactive demo or external video is claimed to have been executed. This is a proposal/report only. No training, executable architecture edits, infrastructure changes or modifications to previous experiments.

## 1. What the complete session covers

| PDF pages | Material | Implication for us |
| --- | --- | --- |
|1-4 | Failure classes and a78.1B/3.46B reference run | Learn observability/recovery economics; do not adopt reference dimensions. |
|5-8 | Healthy loss/gradient/held-out/LR traces; spike versus sustained divergence | Log training state and data/curriculum events together; use a fixed held-out set. |
|9-13 | Attention/output-logit growth, epsilon/embedding scale, precision and data repetition; prevention | QK-norm, output stability and parameter-group decay deserve explicit settings/tests. |
|14-16 | Router drift, expert outliers and balanced-looking but unused experts | Global balance is insufficient; per-layer intrinsic versus actual routing metrics required. |
|17-21 | NaN/spike detectors, deterministic replay, recovery/checkpoint economics | Record replayable batches and full training state; calibrate detectors; keep several good checkpoints. |
|22-28 | Freezing, optimizer/sharding/recompute constraints, hashes and zero gradients | Separate training phases and verify frozen invariance; do not freeze a random base for the current pilot. |
|28-30 | Hardware failure/stragglers/collective hangs | G7 owns GPU/collective health; G6 supplies per-rank timing; G8 correlates signals. |
|31-35 | Silent checkpoint misloads, bad data mixes, seed/accumulation bugs and debugging | Strict loads and invariant checks; finite loss/parameter count alone are not proof. |
|35-40 | Dashboard, alert starts, logging cadence, spike-preserving rollups, private/public views | Define metric semantics before storage and dashboards; do not average away spikes. |
|41-43 | Reference stability cases and V5 decisions | Separate course recommendations from reference-specific settings and open questions. |
|43-49 | Capstone objectives, team ownership and earlier schedule | Programming first, then agentic work and Indian languages; newer instructor task overrides earlier dates. |

The PDF's primary purpose is reliable training, not a new model-size announcement. Its example is50layers, hidden2560,384routed/top6 plus1shared,128000vocabulary,78.1Btotal/3.46Bactive. These are the reference run's dimensions, not expected V5 final parameters. Session13's96-layer statement and Session15's example cannot be combined into a synthesized official shape. The newer instruction says TSAI supplies sizes31Oct.

## 2. Exact V5 direction, PDF42-43

The course proposes QK-norm in every attention layer, output z-loss, gradient clipping1.0, no embedding weight decay and long warmup. It calls for NaN checks, rolling spike score and EMA z-score; five per-layer routing metrics plus MaxVio; trainable-only optimizer groups, per-part gradient checks and frozen hashes; ClickHouse rollups/private Grafana/read-only public view.

Open: checkpoint interval, calibrated alert limits, alert-response ownership, and freeze schedule. The clipping value1.0 is more specific than Session10's earlier open threshold question, but should still be monitored on the actual architecture. Output z-loss coefficient is not fixed by the V5 decision paragraph: the earlier1e-4 example is a provisional reference value. Do not copy the reference epsilon1e-15 or learned-embedding initialization into our Kronecker projection.

The course's recommendations constrain the next experiment plan; they do not retroactively make our existing AdamW/Muon proof runs incorrect or change their recorded configs. They also do not prove a50-step run has production stability.

## 3. What metrics we need

metrics_proposal.json defines34 proposed metrics with scope, formulas, cadences, owners and current implementation status. Names/formulas beyond the PDF's high-level labels are explicitly Team5 proposals for agreement with G6/G8.

### Core model health

- Next-token CE, output z-loss, balance loss, router z-loss if added, and future MTP loss are separate quantities with separate coefficients. Track total objective too.
- Fixed held-out CE by domain/language with contributing token counts. Current32fixedwindows do not establish balanced multilingual/code coverage.
- Pre-clip global gradient norm; clipping fraction; actual learning rate for each optimizer/module role; per-layer/role update-to-weight ratio.
- Largest attention logit by layer/head, explicitly before or after QK normalization and any clipping. Diagnostic collection must not materialize a huge long-context matrix merely to log it.
- Kronecker-output activation RMS as a Team5 embedding-scale diagnostic.

### Six essential per-layer routing signals

Let E be routed expert count, k the number selected, and q be the unbiased positive router scores normalized over ALL routed experts. For softmax, q is already the probability vector; for other score transforms the diagnostic normalization must be specified. This is a logging convention, not a change to mixture weights.

1. Dead fraction: routed experts receiving zero assignments over a specified window / E.
2. Entropy: average of -sum(q log q); also optionally H/log(E), E>1.
3. Intervention: proposed slot-replacement fraction1-|intrinsic_topk intersect selected_topk|/k, averaged over valid tokens. Also report a separately named fraction of tokens with any changed expert set. These definitions are NOT interchangeable and need G6/G8 agreement.
4. Intrinsic top-k mass: sum of unbiased q for the router's own preferred experts.
5. Selected top-k mass: sum of unbiased q for experts actually selected after selection bias.
6. MaxVio: (largest global routed count - mean global routed count)/mean global routed count.

Counts must be reduced across ranks before computing global imbalance. Exclude shared experts and padded tokens. Across routed experts, assignments must sum to valid_tokens*k. No selection bias in the implementation => intervention is not applicable; zero alone does not demonstrate correctness of a controller that does not exist.

Using post-selection renormalized probabilities to measure selected mass can force the sum to1 and hide the problem. At8experts/top2, uniform-score mass is2/8=0.25; at16/top4 it is also0.25. Interpret masses with E/k and score distribution, not a copied threshold from384/top6.

### Frozen/gradient and data invariants

Report missing-gradient parameters separately from exact-zero gradient elements. A sparse MoE legitimately produces zero gradients for unselected expert weights; not every zero is a bug. Exclude frozen weights from optimizer state/decay, assert unchanged hashes at checkpoints, and re-establish alarm baselines after a freeze/unfreeze transition. Precision-dependent memory estimates must not assume every frozen weight uses2bytes in our FP32 prototype.

Log observed data TOKEN fractions by source/domain/language against planned fractions. A plan saying8percent is not proof the loader consumed8percent. Hash batch/data position so a failure can be replayed with the same model state.

### Systems and recovery

G6: step parts, per-rank stragglers, throughput, peak memory, MFU and exposed communication. Overlapping/nested timing intervals must not simply be summed. G7: checkpoint duration/success/checksum, replay/restart and GPU/collective health. G8: metric buffering/storage, alarms, rollups and dashboards. G5: model hooks and definitions.

## 4. Starting alerts and cadence

From PDF17/36: immediate stop for nonfinite loss/gradients; rolling7sigma against previous1000values; EMA z>2.5 with reference alpha0.97; attention logit warning100; MaxVio>1 or dead experts persisting1000steps; intervention90percent; throughput drop10percent for100steps; frozen mutation stop. These are course starting values, explicitly adjustable. A50-step run cannot validate a1000-step detector. Baseline initialization, variance floor, transition handling and replay actions need G8/G7 agreement and synthetic tests.

The PDF's hardware-alert protocol belongs to G7; writing it into this proposal is not an implemented ability or authorization to remove a node. Exact software/deployment versions require verification at deployment; the PDF's version-sensitive claims are not treated as a current deployment checklist.

Course production cadence: scalar summaries every step, per-layer metrics every10steps, expert heatmaps every100steps, and buffered flush every10steps from G8's earlier task. Recording versus flushing differ. For the tiny50-step engineering check, use an explicitly labeled denser diagnostic override so heatmaps do not disappear entirely.

Rollups:10/100/1000/10000-step buckets retain min,max,first,last,mean. Team5 proposes adding count, window boundaries and extremum step indices so aggregation and plotting remain correct. Run identifiers/config hashes/phase/rank/layer/role are dimensions. Expert IDs should appear in the lower-frequency heatmap stream to control cardinality.

## 5. Proposed enhancements, in a useful order

| Priority | Change | Why | Acceptance before larger runs |
| --- | --- | --- | --- |
|P0 | Add the metric contract and phase/data event records | Detect silent faults before pursuing lower loss | Known synthetic bad cases trigger the intended signal; unaffected reference calculations stay unchanged. |
|P1 | Independent AdamW input/head groups; no input decay; clipping1.0 course candidate | Align with S11/S15 and make role-specific rates/decay possible | Exhaustive/disjoint optimizer coverage; norm/input exclusions; actual rates/updates logged. |
|P2 | QK-norm in every attention layer | Course's strongest attention-stability direction | Independent FP64 output/gradient reference; explicit axes/epsilon/gains/RoPE order. |
|P3 | Exact chunked output z-loss alongside NTP CE | Control logit drift without replacing exact CE | Dense versus chunked value/gradient agreement, including padding and large finite logits. |
|P4 | Selection-only balancing bias plus separate sequence loss and global counts | S14/S15 routing direction | Construct controlled router preferences/loads; bias changes only selection; verify all five signals. |
|P5 | Midpoint as a separate residual implementation | Instructor benchmark direction/source now located | Inverse error and reconstruction gradients versus stored reference; explicit h/startup/readout; stress at depth. |
|P6 | Normal versus latent MoE with optional latent normalization | References expose expert-space/normalization choices | Match intended budget, preserve tokenizer/data, define normalization from source model code. |
|P7 | Output-head factorization and MTP | Addresses S9 output cost and intended predictor direction | Separate matched-quality/head-cost tests; source/implementation contracts from G4. |

Run each change separately where attribution matters. A combined stability bundle can be a later integration check, but cannot tell which component caused an improvement. Do not add unsupported flags that silently do nothing. Current AdamW epsilon1e-8 remains a controlled starting hypothesis unless a targeted epsilon experiment justifies changing it. Midpoint, long-context algorithms, MTP and new output heads remain pending implementations.

## 6. Concrete total-100M experimental proposal

This is my proposed engineering proxy, not TSAI's expected final configuration. Keep Brahmic131072 and exact-byte Kronecker inputs. Start with ordinary residuals and the existing FP32 control; add midpoint only after its independent checks. Initial context256, then512 after memory/throughput measurement. Eight blocks, hidden384, six query heads, two KV heads, head dimension64, expert FFN512, one shared expert. QK RMSNorm with gains shared across heads adds128parameters per block in this estimate; that exact variant is a Team5 proposal, not specified by the PDF.

| Arm | Routed experts / top-k | Routed hidden width | Analytic TOTAL parameters | Meaning |
| --- | --- | --- | ---: | --- |
|Normal |8 /2 |384 |99,140,992 |Preserves instructor benchmark topology. |
|Latent same topology |8 /2 |192 |81,446,272 |Measures bottleneck/cost tradeoff; NOT a matched-size quality comparison. |
|Latent scaled experts |16 /4 |192 |100,345,216 |Matches leading routed-expert parameter and active-matrix terms; projection/router overhead still differs. |

All counts assume dense untied full-vocabulary head, dynamic Kronecker projection, sigmoid attention gates, one full-width shared SwiGLU expert, trainable RMSNorm gains, optional QK norm as described, no biases, no MTP, no latent-output norm and no extra startup/readout parameters. Counts are analytical; instantiate the chosen implementation before accepting exact totals.

The output classifier alone is50,331,648parameters in each arm. That is why the S9/G4 output-head comparison is high value. A factorized head would change the total and require re-budgeting. Do not preserve the100M label by silently widening another part during an ablation.

For fairness, keep tokenizer/data order/held-out strata/global valid-token budget and schedule controls fixed, tune optimizer comparisons comparably, and report parameter/active-compute/memory differences. A50-step pair checks engineering repeatability, not language-model capability. No GPU-hour promise is inferred from another architecture's throughput. Measure new tiny/Kaggle performance before selecting the pilot token budget.

## 7. What granularity we can infer from all the clues

We CAN infer schema granularity: per-layer mixer and dense/MoE schedules; Q/K/V geometry; separate latent/routed/shared expert widths; per-role optimizer rates/decay; output-head versus exact loss versus MTP; training phase/precision/cache distinctions; residual method/step/startup; phase-specific freezing; per-layer routing/attention and per-role gradients; topology/recompute/checkpoint semantics; evidence identity.

We CANNOT infer final layer count, width, head count, expert count, latent ratio, target context or GPU count. Session13 states96layers, Session15 analyzes50layers, the references vary widely, and the latest task explicitly defers sizes. Architectural clues explain WHAT to configure, not WHICH production values to guess. Same vocab size in another model never replaces the Brahmic artifact hash.

Session15's role table confirms the G5/G4/G6/G7/G8 boundary: G5 tests choices/writes config; G4 proves KE input/output; G6 profiles/correctness/optimizes; G7 checkpoints/restarts/layout; G8 owns monitoring/storage. Programming quality is the first stated project priority, followed by agentic work and Indian languages. Evaluate those through G9's uncontaminated fixed sets; training loss alone is not a substitute.

The PDF's earlier timeline has3Nov config freeze/14Nov launch, while the newer task supplied in chat states14Nov config freeze and current week1 dates. Preserve the newer instructor task as authority; do not let this older table reset deadlines or revive earlier data rules.

## Deliverables and limitations

- config_design_v4.json: previous140-field design plus S15 stability/recovery/monitoring/freezing proposals; non-executable, sourced, production sizes still open.
- metrics_proposal.json:34metric definitions and starting-alert contract, not a working G8 logger.
- proxy_size_proposals.json: analytic candidate counts and assumptions, not trained models.
- audit.json: source/structure/open-value report from the proposal checker.

No runtime files or completed evidence were modified, no training was started, and no infrastructure service was deployed.
