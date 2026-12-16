import pathlib,subprocess,sys,os,json
r=pathlib.Path('outputs/team5-master-review').resolve();e=r/'teams/05-architecture/evidence';env=os.environ.copy();env['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
results=[]
for pattern in ['test_config.py','test_master_release.py','test_reversibility_contract.py','test_frontier.py']:
 p=subprocess.run([sys.executable,'-m','unittest','discover','-s','teams/05-architecture/tests','-p',pattern,'-v'],cwd=r,env=env,capture_output=True,text=True,encoding='utf8')
 (e/('reversibility_'+pattern+'.txt')).write_text(p.stdout+p.stderr,encoding='utf8')
 print(pattern,p.returncode,flush=True)
 if p.returncode:raise RuntimeError(p.stdout+p.stderr)
 results.append(dict(pattern=pattern,exit_code=0,output=p.stdout+p.stderr))
(e/'reversibility_targeted_tests.json').write_text(json.dumps(results,indent=2),encoding='utf8')
