import hashlib
from pathlib import Path
import zipfile

root = Path(__file__).resolve().parents[1]
bundle = root / 'outputs/kas-real-text-probe-2026-11-24'
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

# Normalize this new supplement only; never change the already shared bundle.
for p in bundle.iterdir():
    if p.suffix in {'.json', '.txt', '.py'}:
        p.write_bytes(p.read_bytes().replace(b'\r\n', b'\n'))
lines = [f'{sha(p)}  {p.name}\n' for p in sorted(bundle.iterdir()) if p.name != 'SHA256SUMS']
(bundle / 'SHA256SUMS').write_bytes(''.join(lines).encode('ascii'))
assert b'\r' not in (bundle / 'SHA256SUMS').read_bytes()
archive = bundle.with_suffix('.zip')
with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for p in sorted(bundle.iterdir()):
        z.write(p, p.name)
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    for line in z.read('SHA256SUMS').decode('ascii').splitlines():
        digest, name = line.split('  ', 1)
        assert hashlib.sha256(z.read(name)).hexdigest() == digest
archive.with_suffix('.zip.sha256').write_bytes(f'{sha(archive)}  {archive.name}\n'.encode('ascii'))
# A separate LF checksum file helps peers use the original bundle unchanged.
old = root / 'outputs/kas-export-rehearsal-2026-11-24/SHA256SUMS'
(root / 'outputs/kas-export-rehearsal-2026-11-24-SHA256SUMS-LF.txt').write_bytes(old.read_bytes().replace(b'\r\n', b'\n'))
print(f'{archive}\nBytes: {archive.stat().st_size}\nSHA256: {sha(archive)}')
