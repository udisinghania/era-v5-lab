"""Local evidence runner: real G5 CUDA/bf16 CLI, step-zero commit, stop and resume."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

parser = argparse.ArgumentParser()
parser.add_argument('--repo', type=Path, required=True)
parser.add_argument('--evidence', type=Path, required=True)
parser.add_argument('--tokenizer', type=Path, required=True)
args = parser.parse_args()
root = args.evidence
root.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
env = os.environ.copy()
env['PYTHONPATH'] = os.pathsep.join([
    env.get('PYTHONPATH', ''), str(args.repo / 'teams/07-infrastructure'),
    str(args.repo / 'teams/08-monitoring/metrics_logger'),
])
env['V5_RUNS_DIR'] = str(root / 'exit-notes')
common = [
    sys.executable, 'teams/05-architecture/harness/train_week2.py',
    '--config', 'teams/05-architecture/configs/arms/kas_v2_cuda_validation.yaml',
    '--tokenizer', str(args.tokenizer), '--tokenizer-release', 'frozen-p1536',
    '--byte-table', 'teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz',
    '--train-data', str(root / 'train.jsonl'), '--heldout-data', str(root / 'heldout.jsonl'),
    '--device', 'cuda', '--smoke', '--smoke-steps', '3',
    '--logger-factory', 'g5_adapter:make_writer', '--expert-load-every', '1',
]
info = {
    'torch': torch.__version__, 'cuda': torch.version.cuda,
    'gpu': torch.cuda.get_device_name(), 'capability': torch.cuda.get_device_capability(),
    'bf16_supported': torch.cuda.is_bf16_supported(),
    'base_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=args.repo, text=True).strip(),
    'runs': [],
}

def run(name, extra):
    output = root / name
    if output.exists():
        raise FileExistsError(f'Preserve existing run: {output}')
    command = [*common, '--out', str(output), *extra]
    print(f'Starting {name}', flush=True)
    started = time.monotonic()
    with (root / f'{name}.log').open('w', encoding='utf8') as log:
        process = subprocess.run(command, cwd=args.repo, env=env, stdout=log, stderr=subprocess.STDOUT,
                                 timeout=1200, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    record = {'name': name, 'command': command, 'exit_code': process.returncode,
              'seconds': time.monotonic() - started}
    info['runs'].append(record)
    (root / 'cuda-cli-report.json').write_text(json.dumps(info, indent=2), encoding='utf8')
    print(json.dumps(record), flush=True)
    if process.returncode != 0:
        print((root / f'{name}.log').read_text(encoding='utf8')[-10000:], flush=True)
        raise RuntimeError(f'{name} exited {process.returncode}')
    return output

baseline = run('cuda-baseline', [])
committed = ['--checkpoint-store', str(root / 'store'), '--run-id', 'kas-cuda-validation', '--checkpoint-at-start']
first = run('cuda-stopped', [*committed, '--stop-after', '1'])
resumed = run('cuda-resumed', [*committed, '--resume-committed'])

def same(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and np.array_equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b

a = torch.load(baseline / 'checkpoint.pt', map_location='cpu', weights_only=False)
b = torch.load(resumed / 'checkpoint.pt', map_location='cpu', weights_only=False)
checks = {name: same(a[name], b[name]) for name in
          ('model', 'optimizer', 'stream', 'torch_rng', 'cuda_rng', 'python_rng', 'numpy_rng')}
checks['loss_trace'] = (baseline / 'losses.txt').read_bytes() == (resumed / 'losses.txt').read_bytes()
checks['step_zero_preserves_first_loss'] = (
    (baseline / 'losses.txt').read_text().splitlines()[:1] == (first / 'losses.txt').read_text().splitlines()
)
man = json.loads((resumed / 'manifest.json').read_text())
checks['bf16_recorded'] = man['config']['run']['dtype'] == 'bf16' and man['device'] == 'cuda'
checks['gradient_accumulation'] = man['config']['run']['batch_size'] == 2 and man['config']['run']['micro_batch_size'] == 1
checks['full_p1536'] = man['config']['model']['vocab_size'] == 131072
checks['t2_weights'] = man['config']['model']['n_embd'] == 512 and man['config']['model']['n_layer'] == 8
checks['head_sgd_off'] = not man['config']['optim'].get('head_sgd', False)
checks['tst_off'] = not man['config']['run'].get('tst', False)
entries = [json.loads(line) for line in (root / 'store/kas-cuda-validation/commits.jsonl').read_text().splitlines()]
checks['committed_step_zero'] = any(row['step'] == 0 for row in entries)
info['checks'] = checks
info['parameters'] = man['parameters']
info['passed'] = all(checks.values())
(root / 'cuda-cli-report.json').write_text(json.dumps(info, indent=2), encoding='utf8')
print(json.dumps(info, indent=2), flush=True)
if not info['passed']:
    raise AssertionError(checks)
