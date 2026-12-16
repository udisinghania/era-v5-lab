import pathlib,json,hashlib,zipfile
B=pathlib.Path.cwd();R=B/'outputs/team5-session15-review';p=R/'metrics_proposal.json';m=json.loads(p.read_text(encoding='utf-8'));template=m['metrics'][0]
for name,definition,pages,status in [('loss_total','NTP + explicitly weighted output-z/router-z/balance/MTP terms; log every coefficient and unweighted term',[35,42],'partial_v2'),('loss_router_z','Router logsumexp-squared regularizer with its own coefficient; separate from output z-loss',[14,16],'not_implemented')]:
 row=dict(template);row.update(name=name,definition=definition,implementation_status=status,source=dict(ids=['S15','TEAM5'],pdf_pages=pages,reason='Course objective monitoring; exact composed objective is an explicit Team5 contract.'),notes='Must not merge different regularizers under a generic loss name.');m['metrics'].append(row)
p.write_text(json.dumps(m,indent=2)+'\n',encoding='utf-8')
p=R/'REVIEW_AND_PROPOSALS.md';s=p.read_text().replace('defines32 proposed metrics','defines34 proposed metrics').replace(':32metric definitions',':34metric definitions');p.write_text(s,encoding='utf-8')
# Independent check that the counting expression reproduces an actual recorded V2 model.
def count(d,L,h,kv,f,E,z,qk):return 8192*d+131072*d+L*(2*d*d+2*d*kv*(d//h)+d*h)+(2*L+1)*d+(L*2*(d//h) if qk else 0)+L*E*3*z*f+L*3*d*f+L*d*E+(L*2*d*z if z!=d else 0)
assert count(96,2,3,1,192,8,96,False)==json.loads((B/'outputs/team5-config-playground-v2/runs/normal_mixed_a/manifest.json').read_text())['parameters']['total']
proxies=json.loads((R/'proxy_size_proposals.json').read_text());assert proxies['normal']['estimate']['parts']['routed']==proxies['latent_matched_leading_routed_terms']['estimate']['parts']['routed'];assert proxies['normal']['estimate']['active_routed_matrix_parameters_per_token']==proxies['latent_matched_leading_routed_terms']['estimate']['active_routed_matrix_parameters_per_token']
O=B/'outputs/team5-config-v0-submission';S=B/'outputs/team5-architecture-sandbox-2026-10-25';V=B/'outputs/team5-config-playground-v2'
def hashes(root):return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
assert hashes(O)==json.loads((S/'reports/original_submission_before.json').read_text());assert hashes(S)==json.loads((V/'reports/previous_experiment_before.json').read_text())
for run in V.joinpath('runs').iterdir():
 if (run/'manifest.json').exists():
  d=json.loads((run/'manifest.json').read_text())
  for name,digest in d['source_hashes'].items():assert hashlib.sha256((V/'harness'/name).read_bytes()).hexdigest()==digest
report=dict(session15_pdf_pages_read=49,pdf_sha256=hashlib.sha256(pathlib.Path('C:/Users/udisi/Downloads/session 15.pdf').read_bytes()).hexdigest(),metrics_defined=len(m['metrics']),analytic_formula_reproduces_recorded_v2_count=True,matched_leading_routed_terms_verified=True,original_and_experiments_preserved=True,training_launched=False,proposal_not_executable=True)
(R/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
archive=B/'outputs/team5-session15-review.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
 for p in R.rglob('*'):
  if p.is_file() and '__pycache__' not in p.parts:z.write(p,pathlib.Path(R.name)/p.relative_to(R))
print(json.dumps(report));print('Archive bytes',archive.stat().st_size)
