from pathlib import Path
import json,hashlib
root=Path(__file__).resolve().parent
for name,want in json.loads((root/'source-manifest.json').read_text())['files'].items():
    path=root/name
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    assert h.hexdigest()==want, 'Changed package file: '+name
print('All package checksums passed.')
