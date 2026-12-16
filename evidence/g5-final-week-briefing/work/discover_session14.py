import concurrent.futures as cf
import json, re, time, urllib.request, urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'session14-catalog'
OUT.mkdir(exist_ok=True)
def get(url):
    req=urllib.request.Request(url,headers={'User-Agent':'G5-growth-planning-review','Accept':'application/vnd.github+json'})
    try:
        with urllib.request.urlopen(req,timeout=25) as r:
            return json.load(r)
    except Exception as e:
        return {'_error':str(e),'url':url}

known={
 'udisinghania':[('udisinghania/ERAv5','Week 14')],
 'kunal2016':[('kunal2016/mixture-of-experts','')],
 'patilvijay23':[('patilvijay23/llm-erav5','s14')],
 'pradeep-kumar-gs':[('pradeep-kumar-gs/ERAv5-public','s14')],
 'TharunSivamani':[('TharunSivamani/Dense-to-MoE','')],
 'RaviNaik':[('RaviNaik/ERA','v5/session14/moe_experiments')],
 'pyru':[('pyru/S14_ERAv5','')],
}
def user_repos(c):
    login=c['login']; cache=OUT/f'{login}-repos.json'
    if cache.exists():return json.loads(cache.read_text())
    repos=[]; errors=[];complete=False
    for page in range(1,6):
        data=get(f'https://api.github.com/users/{login}/repos?per_page=100&type=owner&sort=updated&page={page}')
        if isinstance(data,dict):errors.append(data);break
        repos.extend(data)
        if len(data)<100:complete=True;break
    candidates=[]
    for r in repos:
        name=r['name']; description=r.get('description') or ''
        if name.lower()=='era-v5-lab':continue
        score=0
        if re.search(r'(?:era.?v?5|erav5|tsai|school.of.ai)',name+' '+description,re.I):score+=5
        if re.search(r'(?:s0?14(?:\b|_)|session.?14|week.?14|dense.to.moe|mixture.of.experts)',name+' '+description,re.I):score+=9
        if re.search(r'^era$|^era[-_]|^moe$|^s14',name,re.I):score+=4
        if score:candidates.append({'repo':r['full_name'],'branch':r['default_branch'],'score':score,'description':description,'fork':r['fork'],'url':r['html_url']})
    candidates.sort(key=lambda x:-x['score'])
    result={'login':login,'contributions':c['contributions'],'repositories_checked':len(repos),'complete_repo_listing':complete,'errors':errors,'candidates':candidates,'known':known.get(login,[])}
    cache.write_text(json.dumps(result,indent=2))
    return result

if __name__=='__main__':
    contributors=json.loads((ROOT/'review-current/contributors-1.json').read_text(encoding='utf-8-sig'))
    while contributors and isinstance(contributors[0],list):contributors=[x for sub in contributors for x in sub]
    results=[]
    with cf.ThreadPoolExecutor(max_workers=5) as pool:
        for r in pool.map(user_repos,contributors):
            results.append(r)
            print(r['login'],r['repositories_checked'],len(r['candidates']),'complete',r['complete_repo_listing'],flush=True)
    (OUT/'contributors-discovery.json').write_text(json.dumps(results,indent=2))
    print('DONE',len(results),'candidates',sum(len(r['candidates']) for r in results),'errors',sum(bool(r['errors']) for r in results),flush=True)
