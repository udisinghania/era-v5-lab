from pathlib import Path
import os, subprocess, sys
root = Path('/kaggle/working/team5_bundle/harness')
os.chdir(root)
helpers = "\n\n# Original dataset gzip hashes mapped to independently computed plaintext hashes.\n# This preserves verification when Kaggle decompresses files during upload.\nKNOWN_DECOMPRESSED_SHA256 = {\n    '10f1d0d10888d05a0f52829deaa6a06412dedbf70448caed47e0a0d2708471c0': '72129fad3414f99bc6d34e0c8e0a981ad3d9070417dd23c1a2570021ebddbfac',\n    '8a76b0907353550020dac7659d55cf5178aff8d40ef402289e6ee899f8ddf0aa': '61ee30c2d795d28fb0a6c45f92939dbf3324c1c58a9d235e0727e2ef7214f31c',\n}\n\ndef open_jsonl(path):\n    import gzip\n    path = pathlib.Path(path)\n    if path.exists():\n        return gzip.open(path, 'rt', encoding='utf-8')\n    plain = path.with_suffix('')\n    if path.name.endswith('.jsonl.gz') and plain.is_file():\n        return plain.open('rt', encoding='utf-8')\n    raise FileNotFoundError(f'Neither {path} nor {plain} exists')\n\ndef verify_dataset_file(root, name, info):\n    path = pathlib.Path(root) / name\n    if path.is_file():\n        expected = info['sha256']\n    elif name.endswith('.jsonl.gz') and path.with_suffix('').is_file():\n        path = path.with_suffix('')\n        expected = info.get('uncompressed_sha256') or KNOWN_DECOMPRESSED_SHA256.get(info['sha256'])\n        if not expected:\n            raise ValueError('No independently recorded plaintext hash for ' + name)\n    else:\n        raise FileNotFoundError('Missing dataset file: ' + str(path))\n    if sha256(path) != expected:\n        raise ValueError('Dataset hash mismatch: ' + name)\n"
p = root/'common.py'
s = p.read_text(encoding='utf-8-sig')
if 'KNOWN_DECOMPRESSED_SHA256' not in s:
    p.write_text(s + helpers, encoding='utf-8')
p = root/'data.py'
s = p.read_text(encoding='utf-8-sig')
if 'from common import open_jsonl' not in s:
    s = s.replace('import numpy as np', 'import numpy as np\nfrom common import open_jsonl')
s = s.replace("with gzip.open(root/(split+'.jsonl.gz'),'rt',encoding='utf-8') as f:", "with open_jsonl(root/(split+'.jsonl.gz')) as f:")
p.write_text(s, encoding='utf-8')
p = root/'run.py'
s = p.read_text(encoding='utf-8-sig')
if 'exact_byte_buffers,verify_dataset_file' not in s:
    s = s.replace('from common import read_config,parameter_estimate,sha256,exact_byte_buffers', 'from common import read_config,parameter_estimate,sha256,exact_byte_buffers,verify_dataset_file')
s = s.replace("if sha256(root/name)!=info['sha256']:raise ValueError('Dataset hash mismatch: '+name)", 'verify_dataset_file(root,name,info)')
p.write_text(s, encoding='utf-8')
command = [sys.executable,'run.py','--config','configs/verification_v0.yaml','--check-inputs','--data-dir',str(DATA_DIR),'--tokenizer',str(TOKENIZER)]
result = subprocess.run(command, capture_output=True, text=True)
print(result.stdout)
print(result.stderr)
if result.returncode:
    raise RuntimeError('Input check still failed; share the traceback printed above.')
print('PASS: input integrity verified, including decompressed JSONL. No training started.')
