import concurrent.futures,datetime,hashlib,json,pathlib,urllib.request
R=pathlib.Path('outputs/team5-v5-decision-review');D=R/'reference_configs';D.mkdir(exist_ok=True)
repos={'olmoe':'allenai/OLMoE-1B-7B-0125','lfm':'LiquidAI/LFM2.5-24B-A2B','mimo':'XiaomiMiMo/MiMo-V2.6-Flash-RL','deepseek':'deepseek-ai/DeepSeek-V4.1-Flash','glm':'zai-org/GLM-5.3-Flash','kimi':'moonshotai/Kimi-K3','nemotron':'nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16'}
def fetch(pair):
 key,repo=pair;url=f'https://huggingface.co/{repo}/resolve/main/config.json'
 try:
  with urllib.request.urlopen(url,timeout=45) as response:
   raw=response.read();headers=dict(response.headers);final=response.url
  config=json.loads(raw);(D/f'{key}.json').write_bytes(raw)
  commit=headers.get('X-Repo-Commit') or headers.get('x-repo-commit')
  if not commit and '/resolve-cache/models/' in final:commit=final.split('/resolve-cache/models/',1)[1].split('/')[2]
  return key,dict(status='DOWNLOADED',repo=repo,requested_url=url,final_url=final,commit=commit,sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),retrieved_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
 except Exception as e:return key,dict(status='FAILED',repo=repo,error=str(e))
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:result=dict(pool.map(fetch,repos.items()))
(R/'reference_manifest.json').write_text(json.dumps(result,indent=2)+'\n')
for k,v in result.items():print(k,v['status'],v.get('bytes'),v.get('commit'),v.get('error',''))
