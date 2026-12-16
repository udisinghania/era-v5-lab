from pathlib import Path
import io
import os
import subprocess
import sys
import tarfile

work = Path(__file__).resolve().parent
repo = work / 'linux1750-source'
storage = Path('/mnt/d/codex-validation/pr1750-20261209')
python = '/tmp/codex-pr1750-runtime-214/bin/python'
control = Path('/tmp/codex-pr1750-main-control')
assert not control.exists()
control.mkdir()
blob = subprocess.check_output(['git', 'archive', '90a51169723f6ba3ef0f992d453798145929cce5',
                                'teams/02-data-b', 'teams/08-monitoring/data_run'], cwd=repo)
with tarfile.open(fileobj=io.BytesIO(blob)) as archive:
    archive.extractall(control, filter='data')
env = dict(os.environ, OMP_NUM_THREADS='1', TMPDIR='/tmp', PYTHONUNBUFFERED='1')
test = 'teams/08-monitoring/data_run/tests/test_load_data_run.py::test_end_to_end_with_team02_stream_v1'
with (storage / 'g8-main-control.log').open('w') as log:
    p = subprocess.run([python, '-m', 'pytest', test, '-q', '-p', 'no:cacheprovider', '--tb=short', '--show-capture=no'],
                       cwd=control, env=env, stdout=log, stderr=subprocess.STDOUT)
print('Main source control exit', p.returncode, flush=True)
subprocess.run([sys.executable, str(work / 'run_linux_validation.py'), 'g8', 'complete'])
