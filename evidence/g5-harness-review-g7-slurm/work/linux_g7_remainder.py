from pathlib import Path
import os
import subprocess
import sys

work = Path(__file__).resolve().parent
storage = Path('/mnt/d/codex-validation/pr1750-20261209')
runtime = Path('/tmp/codex-pr1750-runtime-214')
subprocess.run([sys.executable, str(work / 'setup_linux214.py'), str(storage), str(runtime)], check=True)
temporary = Path('/tmp/codex-pr1750-remainder')
temporary.mkdir(exist_ok=True)
env = dict(os.environ, TMPDIR=str(temporary), OMP_NUM_THREADS='1', PYTHONUNBUFFERED='1')
targets = ['teams/07-infrastructure/support/tests/test_shard_storage.py',
           'teams/07-infrastructure/ckpt/test_store_errors.py']
command = [str(runtime / 'bin/python'), '-u', '-m', 'pytest', *targets, '-v', '-p', 'no:cacheprovider',
           '--tb=short', '--show-capture=no', f'--junitxml={storage / "1750-linux-g7-remainder.xml"}']
with (storage / '1750-linux-g7-remainder.log').open('w') as log:
    p = subprocess.run(command, cwd=work / 'linux1750-source', env=env, stdout=log, stderr=subprocess.STDOUT)
print('\n'.join((storage / '1750-linux-g7-remainder.log').read_text().splitlines()[-12:]))
sys.exit(p.returncode)
