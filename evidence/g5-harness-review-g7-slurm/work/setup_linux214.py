from pathlib import Path
import os
import subprocess
import sys
import urllib.request

work = Path(__file__).resolve().parent
storage = Path(sys.argv[1]) if len(sys.argv) > 1 else work
storage.mkdir(parents=True, exist_ok=True)
temporary = storage / 'linux-temp'
temporary.mkdir(exist_ok=True)
env = Path(sys.argv[2]) if len(sys.argv) > 2 else storage / 'linux214-env'
if not (env / 'bin/python').exists():
    subprocess.run([sys.executable, '-m', 'venv', '--without-pip', str(env)], check=True)
bootstrap = work / 'pip.pyz'
if not bootstrap.exists():
    urllib.request.urlretrieve('https://bootstrap.pypa.io/pip/pip.pyz', bootstrap)
settings = dict(os.environ, PIP_CACHE_DIR=str(storage / 'linux-pip-cache'), TMPDIR=str(temporary), PIP_DISABLE_PIP_VERSION_CHECK='1')
command = [str(env / 'bin/python'), str(bootstrap), 'install', '--no-compile', '--index-url', 'https://pypi.org/simple',
           '--extra-index-url', 'https://download.pytorch.org/whl/cpu', 'torch==2.14.1+cpu',
           'pytest', 'pytest-subtests', 'numpy', 'PyYAML', 'safetensors', 'boto3', 'requests', 'psutil']
subprocess.run(command, env=settings, check=True)
subprocess.run([str(env / 'bin/python'), '-c', 'import torch,sys; print(sys.version); print(torch.__version__)'], check=True)
