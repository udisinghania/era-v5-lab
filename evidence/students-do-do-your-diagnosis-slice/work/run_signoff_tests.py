import subprocess,sys,pathlib,os,time,json
r=pathlib.Path('outputs/team5-master-review').resolve();e=r/'teams/05-architecture/evidence/signoff';e.mkdir(parents=True,exist_ok=True)
env=os.environ.copy();env['CUBLAS_WORKSPACE_CONFIG']=':4096:8';env['PYTHONHASHSEED']='1234';env['OMP_NUM_THREADS']='1';env['MKL_NUM_THREADS']='1'
cmd=[sys.executable,'-m','unittest','discover','-s','teams/05-architecture/tests','-v'];start=time.time()
with (e/'unit_tests.txt').open('w',encoding='utf8') as out:
 p=subprocess.run(cmd,cwd=r,stdout=out,stderr=subprocess.STDOUT,env=env)
(e/'unit_tests_result.json').write_text(json.dumps({'command':cmd,'exit_code':p.returncode,'seconds':time.time()-start},indent=2));print(p.returncode,flush=True)
