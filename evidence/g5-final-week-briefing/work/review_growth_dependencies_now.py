import ast
import concurrent.futures
import json
from pathlib import Path
import sys
import urllib.request

sys.stdout.reconfigure(encoding='utf-8')
root = Path(__file__).resolve().parent
source = ast.parse((root / 'read_growth_pr_discussions.py').read_text(encoding='utf-8-sig'))
fetch_node = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == 'fetch')
ROOT = root / 'pr-discussions'
ROOT.mkdir(exist_ok=True)
BASE = 'https://api.github.com/repos/theschoolofai/era-v5-lab'
exec(compile(ast.Module(body=[fetch_node], type_ignores=[]), '<fetch>', 'exec'))

jobs = []
for number in [280, 899, 892, 890]:
    for kind, endpoint in [('metadata', f'/pulls/{number}'),
                           ('comments', f'/issues/{number}/comments'),
                           ('reviews', f'/pulls/{number}/reviews'),
                           ('inline', f'/pulls/{number}/comments'),
                           ('files', f'/pulls/{number}/files')]:
        jobs.append((number, kind, endpoint))
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    for result in pool.map(fetch, jobs):
        print(json.dumps(result), flush=True)
