from pathlib import Path
import os
import subprocess
import sys

work = Path(__file__).resolve().parent
repo = work / 'linux1750-source'
storage = Path('/mnt/d/codex-validation/pr1750-20261209')
python = Path('/tmp/codex-pr1750-runtime-214/bin/python')
suite = sys.argv[1]
label = sys.argv[2] if len(sys.argv) > 2 else 'native'
assert suite in ('g7', 'g8', 'g5g8')
targets = {
    'g7': ['teams/07-infrastructure/support/tests/test_ckpt.py',
           'teams/07-infrastructure/support/tests/test_joint_claim_checkpointer.py',
           'teams/07-infrastructure/support/tests/test_shard_storage.py',
           'teams/07-infrastructure/ckpt/test_store_errors.py'],
    'g8': ['teams/08-monitoring'],
    'g5g8': ['teams/05-architecture/tests/test_week2_rollback_recovery.py',
             'teams/05-architecture/tests/test_week2_rollback_branches.py',
             'teams/05-architecture/tests/test_week2_attempt.py'],
}[suite]
temporary = Path('/tmp/codex-pr1750-testdata') / suite
temporary.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONUNBUFFERED='1', TMPDIR=str(temporary))
env['PYTHONPATH'] = str(repo / 'teams/08-monitoring')
for name in ('CLICKHOUSE_URL', 'V5_TEST_REMOTE', 'V5_DEVICE', 'V5_PRODUCTION'):
    env.pop(name, None)
log = storage / f'1750-linux-{suite}-{label}.log'
command = [str(python), '-u', '-m', 'pytest', *targets, '-v', '-p', 'no:cacheprovider',
           '--tb=short', '--show-capture=no', f'--junitxml={storage / ("1750-linux-" + suite + "-" + label + ".xml")}']
with log.open('w', encoding='utf-8') as stream:
    result = subprocess.run(command, cwd=repo, env=env, stdout=stream, stderr=subprocess.STDOUT)
print(f'{suite} exit={result.returncode}; log={log}')
print('\n'.join(log.read_text(encoding='utf-8', errors='replace').splitlines()[-18:]))
sys.exit(result.returncode)
