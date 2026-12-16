import pathlib,json,hashlib,urllib.request,concurrent.futures,datetime,shutil
R=pathlib.Path('outputs/team5-cross-model-config-survey');R.mkdir(exist_ok=True);(R/'configs').mkdir(exist_ok=True)
old=pathlib.Path('outputs/team5-v5-decision-review');manifest=json.loads((old/'reference_manifest.json').read_text())
for k,v in manifest.items():shutil.copy2(old/'reference_configs'/f'{k}.json',R/'configs'/f'{k}.json')
repos={'qwen_flash':'Qwen/Qwen3.8-Flash-Next','qwen_dense':'Qwen/Qwen3.8-27B','gptoss':'openai/gpt-oss-20b','gemma_moe':'google/gemma-4-26B-A4B-it','gemma_dense':'google/gemma-4-31B-it','mistral':'mistralai/Mistral-Small-4-119B-2603','llama4':'meta-llama/Llama-4-Scout-17B-16E-Instruct'}
def fetch(pair):
 k,repo=pair;url=f'https://huggingface.co/{repo}/resolve/main/config.json'
 try:
  with urllib.request.urlopen(url,timeout=30) as r:raw=r.read();headers=dict(r.headers);final=r.url
  c=json.loads(raw);(R/'configs'/f'{k}.json').write_bytes(raw);commit=headers.get('X-Repo-Commit') or headers.get('x-repo-commit')
  if not commit and '/resolve-cache/models/' in final:commit=final.split('/resolve-cache/models/',1)[1].split('/')[2]
  return k,dict(status='DOWNLOADED',repo=repo,requested_url=url,commit=commit,sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),retrieved_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
 except Exception as e:return k,dict(status='FAILED',repo=repo,error=str(e))
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:manifest.update(dict(pool.map(fetch,repos.items())))
(R/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
for k in repos:print(k,manifest[k]['status'],manifest[k].get('bytes'),manifest[k].get('error',''))
