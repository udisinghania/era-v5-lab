import hashlib,json,math,pathlib,statistics,zipfile
B=pathlib.Path.cwd();R=B/'outputs/team5-config-playground-v2';S=B/'outputs/team5-architecture-sandbox-2026-10-25';O=B/'outputs/team5-config-v0-submission'
def hashes(root):return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
assert hashes(S)==json.loads((R/'reports/previous_experiment_before.json').read_text())
assert hashes(O)==json.loads((S/'reports/original_submission_before.json').read_text())
def rows(p):return [json.loads(x) for x in p.read_text().splitlines()]
result=dict(status='PASS',preserved=['Original YAML submission','Completed v1 sandbox'],correctness=json.loads((R/'reports/correctness.json').read_text()),arms={})
for arm in ['normal_mixed','normal_adamw','latent_mixed']:
 run=[]
 for repeat in ['a','b']:
  root=R/'runs'/f'{arm}_{repeat}';m=json.loads((root/'manifest.json').read_text());end=json.loads((root/'COMPLETED.json').read_text());loss=rows(root/'loss_trace.jsonl');val=rows(root/'validation_trace.jsonl');metrics=rows(root/'metrics.jsonl')
  assert len(loss)==50 and len(val)==6
  assert all(math.isfinite(r[k]) for r in loss for k in ['loss','loss_ntp','router_aux_loss'])
  assert all(math.isfinite(r['val_loss_ntp']) for r in val)
  assert statistics.mean(r['loss_ntp'] for r in loss[-10:])<statistics.mean(r['loss_ntp'] for r in loss[:10]) and val[-1]['val_loss_ntp']<val[0]['val_loss_ntp']
  for row in metrics:
   assert math.isfinite(row['gradient_norm_before_clip']) and all(math.isfinite(v) for v in row['update_weight_ratio'].values())
   assert all(sum(v)==row['valid_tokens']*2 for v in row['router_counts'])
  for file,digest in m['source_hashes'].items():assert hashlib.sha256((R/'harness'/file).read_bytes()).hexdigest()==digest
  cfg={'normal_mixed':'config.json','normal_adamw':'normal_adamw.json','latent_mixed':'latent_muon_adamw.json'}[arm];assert hashlib.sha256((R/'configs'/cfg).read_bytes()).hexdigest()==m['config_file_sha256']
  total=sum(x['valid_tokens'] for x in metrics);seconds=sum(x['valid_tokens']/x['tokens_per_second'] for x in metrics)
  run.append(dict(repeat=repeat,parameters=m['parameters']['total'],train_first=loss[0]['loss_ntp'],train_last=loss[-1]['loss_ntp'],validation_initial=val[0]['val_loss_ntp'],validation_final=val[-1]['val_loss_ntp'],targets_per_second=total/seconds,valid_targets=total,peak_gib=max(x['peak_memory_allocated_bytes'] for x in metrics)/1024**3,clipped_steps=sum(x['gradient_clipped'] for x in metrics),final_optimizer_rates=metrics[-1]['optimizer_learning_rates'],optimizer_parameter_names=m['optimizer_groups'],state_sha256=end['state_sha256']))
 for f in ['loss_trace.jsonl','validation_trace.jsonl']:assert (R/'runs'/f'{arm}_a'/f).read_bytes()==(R/'runs'/f'{arm}_b'/f).read_bytes()
 assert run[0]['state_sha256']==run[1]['state_sha256']
 result['arms'][arm]=dict(repeatability='PASS: identical traces and final state',runs=run)
(R/'reports/results.json').write_text(json.dumps(result,indent=2)+'\n')
(R/'reports/resolved_config_for_reading.json').write_text(json.dumps(json.loads((R/'runs/normal_mixed_a/manifest.json').read_text())['config'],indent=2)+'\n')
lines=['# V2 config choices and measured checks','',
'Original submission and completed first sandbox were fingerprinted and remain unchanged. This is a separate research playground. Eight preflight tests and all three independent seed-1234 run pairs passed. Each run: 50 updates, FP32, batch4, context64, 10,301 valid training targets, RTX3070 Laptop; 32 fixed validation windows. No 100M or Kaggle run.','',
'| Arm | Parameters | Train NTP first -> last | Validation before -> after | Targets/s A / B | Repeat |','| --- | ---: | --- | --- | --- | --- |']
for name,d in result['arms'].items():
 a,b=d['runs'];lines.append(f"| {name} | {a['parameters']:,} | {a['train_first']:.6f} -> {a['train_last']:.6f} | {a['validation_initial']:.6f} -> {a['validation_final']:.6f} | {a['targets_per_second']:.0f} / {b['targets_per_second']:.0f} | Loss/validation/final tensors identical |")
lines+=['','## What the comparisons establish','',
'The normal-MoE mixed/AdamW-only pair changes optimizer policy with IDENTICAL model initialization, data and architecture. These short runs are stability/reproducibility observations, not a tuned optimizer comparison: the optimizer learning rates were not independently optimized. The latent variant changes expert width while retaining 8 routed/top2/1 shared; its parameter/compute budget differs, so it is not an iso-cost quality comparison.','',
'Both optimizers have separate config sections and independent peak learning rates. One global gradient norm/clipping operation precedes both steps. The same WSD factor scales each peak rate; final rates in mixed runs are Muon 0.0002 and AdamW 0.00003. Embedding/head matrices and norm/bias parameters are reserved for AdamW. All other eligible internal 2D matrices use Muon. Named exhaustive/disjoint assignments are in run manifests. Norm gains remain trainable; norms/biases are excluded from decay.','',
'Muon uses an own FP32 reference implementation of the PyTorch2.9 documented equations and original rectangular scaling on the existing torch2.5.1 environment. It is not the native torch optimizer, upstream BF16 implementation, or a fused performance implementation. A separate three-update test checked tall and wide matrices against an independently expressed FP64 polynomial reference. This is not the entire independent-reference output/gradient/precision suite requested of G6.','',
'## Switchable versus open','',
'Runnable config supports standard/latent MoE, expert topology, AdamW/mixed policy, MHA/GQA head layouts, attention gate, standard/additive-reversible residuals, stored/reconstruction backward where compatible, and constant/WSD scheduling. Changing config only works for implemented options; unknown or incompatible choices fail validation.','',
'Every runnable setting has a default and source. Instructor evidence motivates the G6 topology/optimizer split. Numeric Muon hyperparameters, ordinary residual control, RMSNorm choice and toy widths are Team5 hypotheses. Pre-LN specifies placement, not normalization type.','',
'Midpoint remains OPEN, per user confirmation that equations are not available. The runnable default uses ordinary residuals explicitly; additive reversible coupling remains an alternative, not a substitute called midpoint. benchmark_contract.json records desired midpoint and unresolved normalization/error/timing protocol. Its audit intentionally reports open values. No midpoint training is claimed.','',
'## More extracted from instructor clarification','',
'- Correctness reference dtype and output/gradient requirements belong to the benchmark contract, with separate FP32/BF16/FP8 tolerance fields. FP8 tolerance and relative-error definition remain unset.','- Timing scope: whole step, data/forward/backward/optimizer and whole blocks have the 5 percent repeat-baseline rule; internal parts are reported without it.','- Two optimizers imply reporting Muon time, AdamW time and global clipping, plus the combined section; that breakdown is a Team5 integration deduction.','- Add expert all-to-all communication and checkpoint-save time; no EP means communication is not exercised, rather than a fabricated benchmark.','- Clarify timing warmup/repeats/statistic, CUDA timing protocol and checkpoint inclusion with G6. These remain open and perfkit remains G6 work.','',
'## Existing suggestion coverage','',
'The pasted response was already substantially represented in v1: explicit attention/norm/activation/input/head/loss, decay grouping, schedule, router settings and diagnostics. V2 adds genuine optimizer selection and standard residuals. It does not implement all future techniques as unchecked flags. BF16/FP8, other norm/head/attention algorithms, production timers and midpoint remain future work with clear source/contracts.','',
'## Reading order','',
'1. reports/resolved_config_for_reading.json for plain values.','2. configs/config.json for the same values with source entries.','3. benchmark_contract.json for deliberately open handoff requirements.','4. harness/check_config.py and harness/optimizers.py for validation/parameter assignment.','5. reports/results.json and runs/* for exact evidence.','']
(R/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
archive=B/'outputs/team5-config-playground-v2.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
 for p in R.rglob('*'):
  if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ['.pt','.pyc']:z.write(p,pathlib.Path(R.name)/p.relative_to(R))
print(json.dumps({k:[{f:x[f] for f in ['parameters','train_first','train_last','validation_initial','validation_final','targets_per_second','clipped_steps']} for x in v['runs']] for k,v in result['arms'].items()},indent=2))
print('ZIP bytes',archive.stat().st_size)
