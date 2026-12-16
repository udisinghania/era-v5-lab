from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

work = Path(__file__).resolve().parent
def run(suite):
    return subprocess.run([sys.executable, str(work / 'run_linux_validation.py'), suite]).returncode
with ThreadPoolExecutor(max_workers=2) as pool:
    results = list(pool.map(run, ('g8', 'g5g8')))
sys.exit(1 if any(results) else 0)
