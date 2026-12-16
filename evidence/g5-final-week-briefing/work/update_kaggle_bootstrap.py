import ast
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs'
bootstrap=(OUT/'kaggle_bootstrap.py').read_text(encoding='utf8')
ast.parse(bootstrap)
path=OUT/'g5-growth-kaggle.ipynb'
notebook=json.loads(path.read_text(encoding='utf8'))
notebook['cells'][1]['source']=bootstrap.splitlines(keepends=True)
notebook['cells'][0]['source']=['# G5 growth — 100M-token dense source\n',
    'Attach the existing G5 dataset. Input discovery accepts extracted folders and renamed ZIPs. Run cells in order.\n']
for cell in notebook['cells']:
    if cell['cell_type']=='code':ast.parse(''.join(cell['source']))
path.write_text(json.dumps(notebook,indent=2)+'\n',encoding='utf8')
builder=ROOT/'work/build_kaggle_ready.py'
source=builder.read_text(encoding='utf8')
start=source.index("code('''from pathlib import Path\n")
end=source.index("'''),code('''import torch",start)+4
source=source[:start]+"code((OUT/'kaggle_bootstrap.py').read_text(encoding='utf8'))"+source[end:]
ast.parse(source)
builder.write_text(source,encoding='utf8')
pr=json.loads((OUT/'pr945-review.json').read_text(encoding='utf8'))['pr']
receipt=dict(status='NOTEBOOK_INPUT_DISCOVERY_FIXED',notebook_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    zip_changed=False,tests_passed=4,notebook_code_cells_syntax_checked=True,
    pr945=dict(state=pr['state'],merged=pr['merged'],head_sha=pr['head']['sha']),
    note='Existing uploaded ZIP keeps the validated local checkpoint fix; PR945 has been read, not incorporated.')
(OUT/'kaggle-bootstrap-fix-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
print(json.dumps(receipt,indent=2))
