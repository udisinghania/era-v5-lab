from pathlib import Path
import ast,hashlib,json,zipfile
r=Path('outputs/team5-kaggle-100m-ddp');source=Path('outputs/team5-week1-audited-v3-attention/teams/05-architecture')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
base_files=['model.py','optimizers.py','input_utils.py','train.py','schema_fields.json','pending_size_fields.json','source_audit.py']
assert all(sha(r/'harness'/name)==sha(source/'harness'/name) for name in base_files)
original_archive=Path('outputs/team5-week1-audited-v3.zip')
assert sha(original_archive)=='9327aafc6e21acf2093c2cfb093b0afef1c88154090b320d7364616d426994dc'
nb=json.loads((r/'KAGGLE_100M_DDP.ipynb').read_text())
for i,cell in enumerate(nb['cells']):
 if cell['cell_type']=='code':ast.parse(''.join(cell['source']))
assert 'OK' in (r/'evidence/ddp_tests.txt').read_text(encoding='utf-8-sig')
verification=dict(total_parameters=99122560,config_errors=0,config_regression_tests_passed=23,
 new_ddp_tests_passed=2,ddp_cpu_gloo=json.loads((r/'evidence/ddp_gloo/verification.json').read_text()),
 full_model_cuda_forward_backward=json.loads((r/'evidence/full_model_cuda_forward_backward.json').read_text()),
 original_v3_zip_unchanged=True,base_model_input_optimizer_and_single_process_trainer_unchanged=True,
 notebook_cells_syntax_checked=True,kaggle_t4_x2_nccl_status='PENDING user smoke run',
 no_full_100m_training_campaign_started=True)
(r/'evidence/verification.json').write_text(json.dumps(verification,indent=2),encoding='utf8')
# Source manifest also makes it easy to check the uploaded bundle later.
files=[p for p in r.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.pyc','.pt','.tmp')]
assert not any('data_cache' in p.parts or 'validation_cache' in p.parts for p in files)
manifest={str(p.relative_to(r)).replace('\\','/'):sha(p) for p in sorted(files) if p.name!='BUNDLE_SHA256.json'}
(r/'BUNDLE_SHA256.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
archive=r.with_suffix('.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
 for p in [*files,r/'BUNDLE_SHA256.json']:z.write(p,p.relative_to(r.parent))
with zipfile.ZipFile(archive) as z:
 assert z.testzip() is None
 for name in ['harness/train_ddp.py','configs/kaggle_100m.yaml','assets/tokenizer.json','KAGGLE_100M_DDP.ipynb','run_kaggle.sh']:
  assert r.name+'/'+name in z.namelist()
print(json.dumps(dict(folder=str(r.resolve()),zip=str(archive.resolve()),zip_bytes=archive.stat().st_size,zip_sha256=sha(archive),entries=len(files)+1),indent=2))
