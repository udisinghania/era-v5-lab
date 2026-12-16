import concurrent.futures
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parent / 'current-dependencies'
ROOT.mkdir(exist_ok=True)
BASE = 'https://api.github.com/repos/theschoolofai/era-v5-lab'

def fetch(job):
    number, kind, endpoint = job
    result, page = [], 1
    while True:
        suffix = '' if kind == 'metadata' else f'?per_page=100&page={page}'
        request = urllib.request.Request(BASE + endpoint + suffix,
            headers={'User-Agent': 'G5-read-only-dependency-review', 'Accept': 'application/vnd.github+json'})
        try:
            with urllib.request.urlopen(request, timeout=35) as response:
                data = json.load(response)
        except Exception as error:
            return {'pr': number, 'kind': kind, 'error': str(error)}
        if kind == 'metadata':
            result = {key: data.get(key) for key in ['number','title','body','state','draft','merged','merge_commit_sha','html_url','updated_at','comments','review_comments','head','base']}
            break
        result.extend(data)
        if len(data) < 100:
            break
        page += 1
    (ROOT / f'{number}-{kind}.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return {'pr': number, 'kind': kind, 'count': len(result) if isinstance(result,list) else None,
            'title': result.get('title') if isinstance(result,dict) else None}

if __name__ == '__main__':
    jobs = []
    for number in [280,899,892,890]:
        for kind, endpoint in [('metadata',f'/pulls/{number}'),('comments',f'/issues/{number}/comments'),
                               ('reviews',f'/pulls/{number}/reviews'),('inline',f'/pulls/{number}/comments'),
                               ('files',f'/pulls/{number}/files')]:
            jobs.append((number,kind,endpoint))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        for item in executor.map(fetch,jobs):
            print(json.dumps(item),flush=True)
