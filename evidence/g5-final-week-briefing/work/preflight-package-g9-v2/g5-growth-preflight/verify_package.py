from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parent
manifest=json.loads((root/'source-manifest.json').read_text(encoding='utf8'))
for name,want in manifest['files'].items():
    path=root/name
    if not path.is_file() or path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest()!=want:
        raise SystemExit('Package checksum failed: '+name)
print('Verified',len(manifest['files']),'package files.')
