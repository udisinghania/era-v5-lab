from pathlib import Path
import subprocess,sys,os,json,platform
team=Path('outputs/g5-week2-harness/teams/05-architecture').resolve();e=team/'results/harness_week2';env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
p=subprocess.run([sys.executable,'-m','unittest','discover','-s',str(team/'tests'),'-p','test_week2*.py','-v'],capture_output=True,text=True,encoding='utf8',env=env,timeout=120)
(e/'unit_tests.txt').write_text(p.stdout+p.stderr,encoding='utf8');print(p.stdout+p.stderr)
import torch,numpy,yaml,tokenizers
(e/'environment.json').write_text(json.dumps({'python':sys.version,'executable':sys.executable,'platform':platform.platform(),'torch':torch.__version__,'numpy':numpy.__version__,'PyYAML':yaml.__version__,'tokenizers':tokenizers.__version__,'cuda_runtime':torch.version.cuda,'gpu':torch.cuda.get_device_name() if torch.cuda.is_available() else None,'cpu_threads_for_repeats':1},indent=2),encoding='utf8')
raise SystemExit(p.returncode)
