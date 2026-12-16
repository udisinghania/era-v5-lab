import sys,json,concurrent.futures as cf,urllib.parse,re
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from catalog_session14 import OUT,tree,get_text
sys.stdout.reconfigure(encoding='utf-8')
def enrich(s):
    if s.get('error'):return s
    text=s.get('readme_text','');branch=s.get('commit') or s.get('branch') or 'main'
    items=s.get('items',[]);r=next((i for i in items if i['name'].lower()=='readme.md'),None)
    if r:
        raw,e=get_text('https://raw.githubusercontent.com/'+s['repo']+'/'+branch+'/'+urllib.parse.quote(r['path']))
        if raw:text=raw
        s['readme_error']=e
    key=(s['repo']+'/'+s['path']).replace('/','--')
    (OUT/(key+'-readme.txt')).write_text(text,encoding='utf-8')
    low=text.lower()
    s['readme_available']=bool(text)
    s['moe_context']=bool(re.search(r'\bmoe\b|mixture.of.experts|upcycl',low))
    s['signals']={k:bool(re.search(pat,low)) for k,pat in {
      'checkpoint_mentioned':r'checkpoint|\.pt\b|safetensors',
      'resume_mentioned':r'resume|restart',
      'multiple_seeds_mentioned':r'(?:2|3|two|three|multiple)[ -]seeds|seed.{0,15}(?:1234|1337)',
      'muon_mentioned':r'muon',
      'swiglu_mentioned':r'swiglu',
      'expert_growth_mentioned':r'grow.{0,25}expert|expert.{0,25}expan|8\s*[→-]+\s*32',
      'control_mentioned':r'control|dense.continu|kept.dense',
      'tests_mentioned':r'pytest|unit.test|test_',
    }.items()}
    s['listed_checkpoints']=[i['path'] for i in s.get('items',[]) if re.search(r'\.(pt|pth|safetensors|ckpt)$',i['name'],re.I)]
    for i in s.get('items',[]):
        if i.get('contentType')=='directory' and i['name'].lower() in ['checkpoints','outputs','results']:
            sub=tree(s['repo'],s.get('branch') or 'main',i['path'])
            s['listed_checkpoints'] += [v['path'] for v in sub.get('items',[]) if re.search(r'\.(pt|pth|safetensors|ckpt)$',v['name'],re.I)]
    s.pop('readme_text',None)
    return s
if __name__=='__main__':
    rows=json.loads((OUT/'screening-results.json').read_text());unique={}
    for r in rows:
        for s in r['submissions']:unique[(s['repo'],s['path'])]=s
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        enriched=list(pool.map(enrich,unique.values()))
    mapping={(s['repo'],s['path']):s for s in enriched}
    for r in rows:r['submissions']=[mapping[(s['repo'],s['path'])] for s in r['submissions']]
    (OUT/'enriched-results.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    print('contributors',len(rows),'contributors_with_locations',sum(bool(r['submissions']) for r in rows),'unique_locations',len(enriched),'moe_readmes',sum(s.get('moe_context',False) for s in enriched),'listing_complete',sum(r['discovery_complete'] for r in rows),flush=True)
    for s in enriched:
        if s.get('moe_context'):print(s['repo'],s['path'],'checkpoint files',len(s['listed_checkpoints']),s['signals'],flush=True)
