"""Keep the native Linux runtime and all tests in the same WSL session."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import json
import subprocess
import sys

work = Path(__file__).resolve().parent
storage = Path('/mnt/d/codex-validation/pr1750-20261209')
runtime = '/tmp/codex-pr1750-runtime-214'
subprocess.run([sys.executable, str(work / 'setup_linux214.py'), str(storage), runtime], check=True)
def run(name):
    proc = subprocess.run([sys.executable, str(work / 'run_linux_validation.py'), name])
    return name, proc.returncode
results = {}
with ThreadPoolExecutor(max_workers=3) as pool:
    futures = [pool.submit(run, name) for name in ('g7', 'g8', 'g5g8')]
    for future in as_completed(futures):
        name, status = future.result()
        results[name] = status
        (storage / 'linux-status.json').write_text(json.dumps(results), encoding='utf-8')
        print('Completed', name, 'exit', status, flush=True)
sys.exit(1 if any(results.values()) else 0)
