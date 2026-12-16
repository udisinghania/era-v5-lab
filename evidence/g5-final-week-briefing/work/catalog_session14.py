import concurrent.futures as cf
import html,json,re,sys,urllib.request,urllib.parse
from html.parser import HTMLParser
from pathlib import Path
from discover_session14 import OUT,known
sys.stdout.reconfigure(encoding='utf-8')
def fetch(url):
    try:
        req=urllib.request.Request(url,headers={'User-Agent':'G5-growth-planning-review'})
        with urllib.request.urlopen(req,timeout=25) as r:return r.read().decode('utf-8','replace')
    except Exception as e:return None,str(e)
def get_text(url):
    v=fetch(url)
    return (v,None) if isinstance(v,str) else v
class Embedded(HTMLParser):
    def __init__(self):super().__init__();self.ins=False;self.buf='';self.data=[]
    def handle_starttag(self,t,a):
        if t=='script' and dict(a).get('data-target')=='react-app.embeddedData':self.ins=True
    def handle_data(self,d):
        if self.ins:self.buf+=d
    def handle_endtag(self,t):
        if t=='script' and self.ins:
            try:self.data.append(json.loads(self.buf))
            except:pass
            self.ins=False;self.buf=''
class Plain(HTMLParser):
    def __init__(self):super().__init__();self.parts=[]
    def handle_data(self,d):self.parts.append(d)
def tree(repo,branch=None,path=''):
    key=repo.replace('/','--')+'--'+(path.replace('/','--') or 'ROOT')
    cache=OUT/(key+'.json')
    if cache.exists():return json.loads(cache.read_text())
    url='https://github.com/'+repo
    if branch or path:url+='/tree/'+(branch or 'HEAD')+('/'+urllib.parse.quote(path) if path else '')
    s,e=get_text(url)
    if e:return {'repo':repo,'url':url,'error':e,'path':path}
    p=Embedded();p.feed(s);route={}
    for d in p.data:
        payload=d.get('payload',{})
        route=payload.get('codeViewTreeRoute') or payload
        if 'tree' in route:break
    t=route.get('tree',{});rd=t.get('readme') or {};pl=Plain();pl.feed(rd.get('richText',''))
    # Repository root pages use the older codeViewRepoRoute/homepage shape.
    if not t:
        def walk(d):
            if isinstance(d,dict):
                if 'items' in d and isinstance(d['items'],list) and any(isinstance(x,dict) and 'path' in x for x in d['items']):return d
                for v in d.values():
                    f=walk(v)
                    if f:return f
            elif isinstance(d,list):
                for v in d:
                    f=walk(v)
                    if f:return f
        for d in p.data:
            t=walk(d) or {}
            if t:break
    result={'repo':repo,'path':path,'url':url,'branch':route.get('refInfo',{}).get('name',branch),'commit':route.get('refInfo',{}).get('currentOid'),'items':t.get('items',[]),'readme_text':'\n'.join(pl.parts),'error':None if t else 'Directory payload not found'}
    cache.write_text(json.dumps(result,indent=2),encoding='utf-8');return result

def recover_profile(r):
    if r['complete_repo_listing']:return r
    login=r['login'];repos=set();errs=[];complete=False
    for page in range(1,6):
        s,e=get_text(f'https://github.com/{login}?tab=repositories&page={page}')
        if e:errs.append(e);break
        matches=re.findall(r'href="/'+re.escape(login)+r'/([^"/?#]+)"',s,re.I)
        repos.update(html.unescape(x) for x in matches)
        if not re.search(r'>\s*Next\s*</a>',s):complete=True;break
    cand=[]
    for name in repos:
        if name.lower()=='era-v5-lab':continue
        if re.search(r'era|tsai|moe|mixture.of.expert|dense.to|session.?14|s14',name,re.I):cand.append({'repo':login+'/'+name,'branch':None,'score':8,'description':'Public profile discovery','fork':None,'url':f'https://github.com/{login}/{name}'})
    r.update({'profile_fallback':True,'profile_listing_complete':complete,'profile_errors':errs,'candidates':r['candidates']+cand,'profile_repositories_seen':len(repos)})
    return r

def session_path(s):return bool(re.search(r'(?:^|/)(?:s(?:ession)?[-_ ]?0?14|week[-_ ]?14|assignment[-_ ]?14|14)(?:\b|_|/)',s,re.I))
def rank(c):
    n=c['repo'].split('/')[-1]
    return (20 if re.search(r's14|session.?14|dense.to.moe|mixture.of.experts',n,re.I) else 0)+(10 if re.search(r'era.?v?5',n,re.I) else 0)+(8 if n.lower()=='era' else 0)+c['score']
def inspect_user(r):
    login=r['login'];cache=OUT/(login+'-screen.json')
    if cache.exists():return json.loads(cache.read_text())
    candidates=sorted(r['candidates'],key=rank,reverse=True)
    selected=[]
    for c in candidates:
        name=c['repo'].split('/')[-1]
        if re.search(r'(?:session|week|assignment|s)[-_ ]?0?(?:[1-9]|1[0-3]|1[5-9]|2\d)(?:\b|_)',name,re.I) and not session_path(name):continue
        selected.append(c)
        if len(selected)==5:break
    seen={c['repo'] for c in selected}
    for repo,path in known.get(login,[]):
        if repo not in seen:selected.insert(0,{'repo':repo,'branch':'main','score':20})
    found=[];examined=[]
    for c in selected:
        repo=c['repo'];branch=c.get('branch');direct=[p for rr,p in known.get(login,[]) if rr==repo]
        root=tree(repo,branch);examined.append({'repo':repo,'error':root.get('error'),'url':root['url']})
        if not branch:branch=root.get('branch')
        paths=set(direct)
        for it in root.get('items',[]):
            if session_path(it.get('path','')):paths.add(it['path'] if it.get('contentType')=='directory' else '')
        if re.search(r's14|session.?14|dense.to.moe|mixture.of.experts',repo.split('/')[-1],re.I):paths.add('')
        for it in root.get('items',[]):
            if it.get('contentType')=='directory' and re.fullmatch(r'v5|erav5|era[-_ ]?v5|assignments?|sessions?|weeks?',it['name'],re.I):
                sub=tree(repo,branch,it['path'])
                for child in sub.get('items',[]):
                    if session_path(child.get('path','')):paths.add(child['path'] if child.get('contentType')=='directory' else it['path'])
        for path in sorted(paths):
            t=tree(repo,branch,path) if path else root
            found.append(t)
    result={'login':login,'contributions':r['contributions'],'candidate_repositories':len(r['candidates']),'repositories_screened':examined,'submissions':found,'discovery_complete':r['complete_repo_listing'] or r.get('profile_listing_complete',False),'errors':r.get('profile_errors',[]),'candidate_limit':5}
    cache.write_text(json.dumps(result,indent=2),encoding='utf-8');print(login,'found',len(found),'screened',len(examined),flush=True);return result

if __name__=='__main__':
    rows=json.loads((OUT/'contributors-discovery.json').read_text())
    with cf.ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(recover_profile,rows))
    (OUT/'discovery-with-fallback.json').write_text(json.dumps(rows,indent=2))
    with cf.ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(inspect_user,rows))
    (OUT/'screening-results.json').write_text(json.dumps(results,indent=2))
    print('DONE',len(results),'submissions',sum(len(r['submissions']) for r in results),flush=True)
