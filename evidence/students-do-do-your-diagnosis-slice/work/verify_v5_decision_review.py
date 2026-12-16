import hashlib,json,pathlib,zipfile
B=pathlib.Path.cwd();R=B/'outputs/team5-v5-decision-review';O=B/'outputs/team5-config-v0-submission';S=B/'outputs/team5-architecture-sandbox-2026-10-25';V=B/'outputs/team5-config-playground-v2'
def hashes(root):return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
assert hashes(O)==json.loads((S/'reports/original_submission_before.json').read_text())
assert hashes(S)==json.loads((V/'reports/previous_experiment_before.json').read_text())
for run in ['normal_mixed_a','normal_mixed_b','normal_adamw_a','normal_adamw_b','latent_mixed_a','latent_mixed_b']:
 m=json.loads((V/'runs'/run/'manifest.json').read_text())
 for name,sha in m['source_hashes'].items():assert hashlib.sha256((V/'harness'/name).read_bytes()).hexdigest()==sha
for name,meta in json.loads((R/'reference_manifest.json').read_text()).items():
 assert hashlib.sha256((R/'reference_configs'/f'{name}.json').read_bytes()).hexdigest()==meta['sha256']
report=dict(status='PASS',seven_reference_files_verified=True,original_submission_unchanged=True,first_sandbox_unchanged=True,v2_training_sources_match_recorded_runs=True,training_launched=False)
(R/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
p=R/'REVIEW.md';s=p.read_text().replace('No new training was authorized or launched in this review.','No training was launched in this review.');p.write_text(s,encoding='utf-8')
archive=B/'outputs/team5-v5-decision-review.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
 for p in R.rglob('*'):
  if p.is_file() and '__pycache__' not in p.parts:z.write(p,pathlib.Path(R.name)/p.relative_to(R))
print(json.dumps(report));print('Archive bytes:',archive.stat().st_size)
