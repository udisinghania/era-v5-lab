import pathlib,json,sys,subprocess,copy,yaml,os
r=pathlib.Path(__file__).resolve().parents[3];a=pathlib.Path(os.environ.get('G5_AUDIT_OUT', str(r/'audit/reproduced-audit')));a.mkdir(parents=True,exist_ok=True);folder=a/'adversarial_probes';folder.mkdir(exist_ok=True)
env=os.environ.copy();env['PYTHONPATH']=str(r/'Udit/harness/vendor');results=[]
def run(name,owner,text,args=()):
 path=folder/(name+'.yaml');path.write_text(text,encoding='utf8')
 p=subprocess.run([sys.executable,str(r/owner/'harness/check_config.py'),str(path),*args],capture_output=True,text=True,encoding='utf8',env=env)
 results.append(dict(name=name,owner=owner,exit_code=p.returncode,stdout=p.stdout,stderr=p.stderr));print(name,p.returncode,flush=True)
s=yaml.safe_load((r/'shivman/configs/config_v0.yaml').read_text());s['settings'].append(copy.deepcopy(s['settings'][0]));run('duplicate_logical_setting','shivman',yaml.safe_dump(s))
s='inherits: '+str(r/'deepjyotisaha/configs/tiny/tiny_moe.yaml')+'\nmodel:\n  num_attention_heads: 3 # source: deliberately invalid GQA head geometry\n';run('invalid_head_geometry','deepjyotisaha',s)
s=(r/'revantg/configs/config_v0.yaml').read_text();lines=s.splitlines();lines=[('  project: "era # [ours] fake"' if line.lstrip().startswith('project:') else line) for line in lines];run('quoted_fake_source_tag','revantg','\n'.join(lines)+'\n')
s=(r/'Udit/configs/config_v0.yaml').read_text().replace('padded_vocab_size: 131072','padded_vocab_size: 131073');run('pending_mode_invalid_vocab_padding','Udit',s,['--allow-open-production-sizes'])
(a/'adversarial_probe_results.json').write_text(json.dumps(results,indent=2),encoding='utf8')
