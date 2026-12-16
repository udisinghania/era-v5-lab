import hashlib,json,math,pathlib,statistics,zipfile
B=pathlib.Path.cwd();R=B/'outputs/team5-architecture-sandbox-2026-10-25';O=B/'outputs/team5-config-v0-submission'
def hashes(root):return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
before=json.loads((R/'reports/original_submission_before.json').read_text());after=hashes(O)
assert before==after,'Original submission changed'
(R/'reports/original_submission_integrity.json').write_text(json.dumps(dict(status='UNCHANGED',files_checked=len(before),before_equals_after=True),indent=2))
report={'status':'PASS','scope':'Six tiny independent 50-step single-GPU FP32 runs; one pair per arm. Not a model-quality ranking.','original_submission':'UNCHANGED','arms':{}}
def rows(path):return [json.loads(s) for s in path.read_text().splitlines()]
for arm in ['latent','standard','autograd']:
 results=[]
 for repeat in ['a','b']:
  root=R/'runs'/f'{arm}_{repeat}';manifest=json.loads((root/'manifest.json').read_text());done=json.loads((root/'COMPLETED.json').read_text());loss=rows(root/'loss_trace.jsonl');val=rows(root/'validation_trace.jsonl');metrics=rows(root/'metrics.jsonl')
  assert len(loss)==50 and [l['step'] for l in loss]==list(range(1,51))
  assert len(val)==6 and all(math.isfinite(l[k]) for l in loss for k in ['loss','loss_ntp','router_aux_loss'])
  assert all(math.isfinite(l['val_loss_ntp']) for l in val)
  for m in metrics:
   assert math.isfinite(m['gradient_norm_before_clip'])
   assert all(math.isfinite(v) for v in m['update_weight_ratio'].values())
   assert all(sum(counts)==m['valid_tokens']*manifest['config']['model']['top_k'] for counts in m['router_counts'])
  first=statistics.mean(l['loss_ntp'] for l in loss[:10]);last=statistics.mean(l['loss_ntp'] for l in loss[-10:])
  assert last<first and val[-1]['val_loss_ntp']<val[0]['val_loss_ntp']
  # Runtime source/config fingerprint still matches the files being delivered.
  for file,digest in manifest['source_hashes'].items():assert hashlib.sha256((R/'harness'/file).read_bytes()).hexdigest()==digest
  cfg={'latent':'config.json','standard':'control_standard_moe.json','autograd':'control_stored_activations.json'}[arm]
  assert hashlib.sha256((R/'configs'/cfg).read_bytes()).hexdigest()==manifest['config_file_sha256']
  total_tokens=sum(m['valid_tokens'] for m in metrics);seconds=sum(m['valid_tokens']/m['tokens_per_second'] for m in metrics)
  aggregate=[list(map(sum,zip(*(m['router_counts'][layer] for m in metrics)))) for layer in range(2)]
  results.append(dict(repeat=repeat,total_parameters=manifest['parameters']['total'],output_head_parameters=manifest['parameters']['output_head'],first_train_ntp=loss[0]['loss_ntp'],last_train_ntp=loss[-1]['loss_ntp'],first_ten_train_ntp_mean=first,last_ten_train_ntp_mean=last,initial_validation_ntp=val[0]['val_loss_ntp'],final_validation_ntp=val[-1]['val_loss_ntp'],valid_training_targets=total_tokens,training_step_seconds=seconds,training_step_gpu_hours=seconds/3600,tokens_per_second=total_tokens/seconds,peak_allocated_gib=max(m['peak_memory_allocated_bytes'] for m in metrics)/1024**3,gradient_norm_min=min(m['gradient_norm_before_clip'] for m in metrics),gradient_norm_max=max(m['gradient_norm_before_clip'] for m in metrics),clipped_steps=sum(m['gradient_clipped'] for m in metrics),router_assignment_counts_by_layer=aggregate,state_sha256=done['state_sha256']))
 for name in ['loss_trace','validation_trace']:
  assert (R/'runs'/f'{arm}_a'/(name+'.jsonl')).read_bytes()==(R/'runs'/f'{arm}_b'/(name+'.jsonl')).read_bytes()
 assert results[0]['state_sha256']==results[1]['state_sha256']
 report['arms'][arm]=dict(pair_status='PASS: byte-identical loss/validation and final tensors',runs=results)
# Different backward paths can differ at roundoff; report instead of demanding exact bytes.
for name in ['loss_trace','validation_trace']:
 a=rows(R/'runs/latent_a'/(name+'.jsonl'));b=rows(R/'runs/autograd_a'/(name+'.jsonl'))
 report['reconstruction_vs_autograd_'+name+'_max_abs_loss_difference']=max(abs(x[k]-y[k]) for x,y in zip(a,b) for k in x if 'loss' in k)
report['total_training_step_gpu_hours']=sum(r['training_step_gpu_hours'] for arm in report['arms'].values() for r in arm['runs'])
report['correctness']=json.loads((R/'reports/correctness.json').read_text())
report['optional_100m']=json.loads((R/'reports/optional_100m_inspection.json').read_text())
(R/'reports/results.json').write_text(json.dumps(report,indent=2))
lines=['# Separate architecture experiment: measured results','',
'All six completed tiny runs passed the predeclared reproducibility and stability checks. Original submission integrity: '+str(len(before))+' files unchanged. No 100M training was launched.','',
'Each arm ran twice, independently initialized with seed 1234, on the same RTX 3070 Laptop GPU, PyTorch 2.5.1 / CUDA 12.1, FP32. Each run used 50 optimizer steps, batch 4, context 64 and 10,301 valid training targets. Validation used 32 fixed document windows (1,949 targets), not the full validation mixture.','',
'| Arm | Total parameters | Train NTP: step 1 -> 50 | Held-out NTP: step 0 -> 50 | Targets/s A / B | Peak allocated GiB | Repeat check |','| --- | ---: | --- | --- | --- | --- | --- |']
labels={'latent':'Latent MoE + reconstructed reversible backward','standard':'Full-width MoE + reconstructed reversible backward','autograd':'Latent MoE + stored-activation backward'}
for arm,data in report['arms'].items():
 a,b=data['runs'];lines.append(f"| {labels[arm]} | {a['total_parameters']:,} | {a['first_train_ntp']:.6f} -> {a['last_train_ntp']:.6f} | {a['initial_validation_ntp']:.6f} -> {a['final_validation_ntp']:.6f} | {a['tokens_per_second']:.0f} / {b['tokens_per_second']:.0f} | {a['peak_allocated_gib']:.3f} | Identical traces + final tensors |")
lines+=['','## What changed and what it means','',
'Kronecker-only inputs and exact Brahmic byte mapping were preserved. The runnable config adds a latent routed-expert path, one full-width shared expert, deterministic top-k dispatch, sigmoid-gated attention with shared K/V heads, two reversible residual streams and real reconstruction backward. Optimizer groups exclude norm scales/biases from decay; the short schedule uses 5 warmup updates and 10 linear-decay updates. Loss is exact chunked full-vocabulary CE; head chunks are recomputed for backward.','',
'The main tiny model has '+f"{report['arms']['latent']['runs'][0]['total_parameters']:,}"+' parameters, of which '+f"{report['arms']['latent']['runs'][0]['output_head_parameters']:,}"+' are in the dense output classifier. Kronecker inputs do not remove that classifier.','',
'All per-step loss values and held-out evaluation values match byte for byte WITHIN each repeated pair. Final tensor hashes also match. Comparisons BETWEEN architectures are descriptive: the initializations differ with module shapes, overheads differ, and this is one seed and very little data. A small loss difference does not establish that latent experts are better or worse.','',
'## Reversibility evidence','',
'The inverse test and intentionally broken-inverse sentinel passed. Reconstructed-versus-stored backward parameter gradients agreed to a maximum absolute error of '+f"{report['correctness']['measurements']['cuda_reconstruction_gradient_max_abs_error']:.3g}"+' on the CUDA correctness case. The CPU float64 maximum error was '+f"{report['correctness']['measurements']['cpu_reconstruction_gradient_max_abs_error']:.3g}"+'. These are tested cases, not a guarantee at arbitrary depth.','',
'Reconstruction versus stored-backward maximum training-trace loss difference after training: '+f"{report['reconstruction_vs_autograd_loss_trace_max_abs_loss_difference']:.3g}"+'; maximum validation-trace difference: '+f"{report['reconstruction_vs_autograd_validation_trace_max_abs_loss_difference']:.3g}"+'.','',
'The separate four-block saved-tensor hook check recorded 1,544 elements for reconstruction and 954,644 for ordinary autograd. Those counts include saved parameter REFERENCES and are not unique allocated bytes or an end-to-end GPU memory saving percentage. Use the measured peak memory in the table for full-run memory. Short depth and the large head/optimizer/snapshot overhead limit the total benefit here. Reversibility trades recomputation for retained activations; it does not remove model or optimizer state.','',
'## Diagnostics','',
'Every completed run has finite loss, pre-clip gradient norms, update/weight ratios and final parameters. The report records clipping frequency and expert assignments. Top-k assignment counts were checked against valid target count times k for every layer at every update.','']
for arm,data in report['arms'].items():
 a=data['runs'][0];lines.append(f"- {labels[arm]}: gradient norm {a['gradient_norm_min']:.4f} to {a['gradient_norm_max']:.4f}; clipped {a['clipped_steps']}/50 updates; assignment counts {a['router_assignment_counts_by_layer']}.")
lines+=['','These routing counts diagnose utilization; they do not prove meaningful expert specialization. Timing includes Python dispatch, gradient reductions, parameter snapshots, update diagnostics and device synchronization, and excludes setup/evaluation/checkpoint writes. It is not an optimized kernel benchmark. Total completed-run training-step GPU time: '+f"{report['total_training_step_gpu_hours']:.5f}"+' GPU hours; process startup and input verification add wall time.','',
'## Optional larger model','',
'`configs/optional_100m_kaggle.json` instantiated on CPU with exactly 100,821,888 trainable parameters: 3,145,728 Kronecker projection, 47,344,512 body and 50,331,648 output head. No forward, optimizer update or 100M training was run. Its new custom backward has not been verified under Kaggle DDP. First repeat THIS tiny model on two GPUs, then measure the larger config.','',
'## Remaining limits','',
'- This is a supported subset of session/research mechanisms, not all modern architectures combined. Deferred mechanisms and original sources are in RESEARCH_AS_OF_2026-10-25.md.','- Model depth/width/context choices are Team 5 engineering hypotheses, not TSAI-approved final sizes. G4 KE2 and G8 integration remain outside this sandbox.','- FP32 reconstruction incurs roundoff. At depth, near routing ties, reconstruction can change selection; long/deep/FP16 cases need new correctness gates.','- No model quality, multilingual coverage, long-context capability, production throughput or NVIDIA-scale efficiency gain is established by 50 updates.','- `runs/failed_logging_integration_attempt` preserves an initial incomplete attempt that stopped because the logger read flush_every from the wrong config section. That lookup was corrected before all six successful runs; incomplete evidence is excluded.','- Original files were fingerprinted before and after; they are unchanged. The instructor-required YAML submission is not replaced by this JSON experiment.','',
'## Files to inspect','',
'- `configs/config.json` and `harness/check_config.py`: sources and schema.','- `harness/model.py`: actual mechanisms, including inverse/backward.','- `reports/results.json`: exact measurements and validation assertions.','- `reports/correctness.json`: 12 passed correctness checks.','- `runs/*/{manifest.json,loss_trace.jsonl,validation_trace.jsonl,metrics.jsonl,COMPLETED.json}`: environment, per-step evidence and final-state fingerprints.','- `runs/*/model_final.pt`: final model weights, only 50 updates, not a useful language-model checkpoint.','']
(R/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
print(json.dumps(report,indent=2))
