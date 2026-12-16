from pathlib import Path
import json
import subprocess
import sys
import urllib.request
import xml.etree.ElementTree as ET

work = Path(__file__).resolve().parent
repo = Path(r'D:\github_repos\era-v5-lab')
old_remote = '03f531d97c120805cc6eb5c4bb2aa0a2a203ca2b'
tested = '6b0f20eece8af4acad8061f9948b73ad6ec74e92'
main = '90a51169723f6ba3ef0f992d453798145929cce5'
branch = 'g5-rollback-recovery-integration-tests'
def git(*args):
    return subprocess.check_output(['git', *args], cwd=repo, text=True).strip()
assert git('branch', '--show-current') == branch
assert git('rev-parse', 'HEAD') == tested
assert not git('status', '--porcelain')
root = ET.parse(work / '1750-rebased-main-validation.xml').getroot()
suites = list(root) if root.tag == 'testsuites' else [root]
assert not any(int(s.get('failures', 0)) or int(s.get('errors', 0)) for s in suites)
log = (work / '1750-rebased-main-validation.log').read_text(encoding='utf-8', errors='replace')
summary = next(line for line in reversed(log.splitlines()) if ' passed' in line)
r = subprocess.run(['git', 'credential', 'fill'], input='protocol=https\nhost=github.com\n\n', text=True, capture_output=True, check=True)
c = dict(x.split('=', 1) for x in r.stdout.splitlines() if '=' in x)
headers = {'User-Agent': 'Codex', 'Authorization': 'Bearer ' + c['password'], 'Content-Type': 'application/json'}
api = 'https://api.github.com/repos/theschoolofai/era-v5-lab'
def get(path):
    return json.load(urllib.request.urlopen(urllib.request.Request(api + path, headers=headers)))
def send(url, payload, method='POST'):
    return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=headers, data=json.dumps(payload).encode(), method=method)))
p = get('/pulls/1750')
assert p['head']['sha'] == old_remote and p['draft']
assert get('/pulls/1755')['merged']
body = p['body']
(work / '1750-body-before-ready.md').write_text(body, encoding='utf-8')
start, end = body.index('## G7 dependency'), body.index('## Validation')
body = body[:start] + '''## G7 interface — merged

#1744 and #1755 are merged into main. #1755 supplies `info["rollback"]` on explicit rollback, ordinary resume and fallback (`None` otherwise), including `source_path`, `from_step` and `branch`. It broadcasts the pointer reading and record for cross-rank consistency.

G7 owns shared launcher/restore candidate selection, fencing after all ranks restore, pointer persistence, safe fallback and exact branch naming. This PR contains only G5 changes. The agreed `rollback-<attempt ID>` naming from #1694 stays unchanged.

''' + body[end:]
start = body.index('## Validation')
end = body.index('The new tests hard-terminate', start)
body = body[:start] + f'''## Validation — rebased onto merged main, 9 December 2026

Rebased onto main `90a51169`, which includes #1744 and #1755. Tested rebased code `6b0f20ee`. No separate G7 patch or prototype was used.

- **{summary}**; no failures. The two skips are CUDA-only.
- All five real-G5 recovery cases pass: ordinary resume after a crash before its first rollback commit, safe corrupted-target fallback, exit 78 with no allowed checkpoint, quality exclusion across subsequent committed/native resumes, and the logger hold before writer opening.
- Includes rollback-history helper tests, four existing G5 checkpoint/attempt/rollback files, G7 monitoring tests, G8 adapter tests and the existing G5/G7/G9/G8 metadata-handoff test. These are focused checks, not the complete team suites.
- Explicit rollback values are unchanged: `completed = info["step"]` and `tokens = info["tokens"]` immediately after restore, before event creation. Existing real AdamW/Muon tests verify the source path and token count against restored history.

Historical failure, prototype and pre-merge joint results remain in the integration note. The merged-interface blocker is addressed; this is not distributed or production approval.

''' + body[end:]
body = body.replace('**G7:** review and land #1755; its separate multi-rank tests cover the public-record consistency contract.', '**G7:** #1755 is merged; its separate multi-rank tests cover the public-record consistency contract.')
body = body.replace('Keep draft until the G7 dependency lands and the actual combined changes pass joint validation.', 'The dependency and focused-validation conditions are met; moving to ready for review as requested by TSAI. G5/G8 review remains requested.')
(work / '1750-body-ready.md').write_text(body, encoding='utf-8')
doc = repo / 'teams/05-architecture/docs/ROLLBACK_RECOVERY_INTEGRATION.md'
text = doc.read_text(encoding='utf-8')
text = text.replace('# G5 rollback recovery integration: draft follow-up', '# G5 rollback recovery integration', 1)
top = f'''\nCurrent status (9 December 2026): rebased onto main `90a51169` with #1744 and #1755 merged. The focused rerun passes; the ready-for-review conditions requested by TSAI are met. Historical findings and intermediate dependency states below are retained for traceability. The logger hold and pending G5/G8 reviews remain.\n'''
index = text.index('\n')
text = text[:index + 1] + top + text[index + 1:]
text += f'''
## Rebased merged-main validation — 9 December 2026

Rebased code `{tested}` on merged main `{main}`: **{summary}**, no failures. Both skips are CUDA-only. Same focused helper/recovery, existing G5 checkpoint/attempt/rollback, G7 monitoring and G8 adapter files as the actual-interface run above, including the G9 metadata handoff. All five recovery cases pass. No separately applied G7 changes or prototype is present.

This supersedes the pre-merge dependency state: #1755 is now in main. Following TSAI's request on #1750, the dependency and rerun conditions for ready-for-review are met. Permanent quality exclusion, the logger hold, the strict source-hash rollout boundary and the remaining G5/G8 review requests are unchanged. This one-CPU-process validation does not establish GPU, distributed or production acceptance.
'''
doc.write_text(text, encoding='utf-8', newline='\n')
subprocess.run(['git', 'add', '--', str(doc)], cwd=repo, check=True)
assert git('diff', '--cached', '--name-only') == str(doc.relative_to(repo)).replace('\\', '/')
subprocess.run(['git', 'diff', '--cached', '--check'], cwd=repo, check=True)
subprocess.run(['git', 'commit', '-m', 'G5: record rollback recovery checks on merged main'], cwd=repo, check=True)
subprocess.run([sys.executable, 'tools/pr_hygiene_check.py', '--repo', str(repo), '--base', main, '--head', 'HEAD', '--body-file', str(work / '1750-body-ready.md')], cwd=repo, check=True)
subprocess.run(['git', 'push', f'--force-with-lease=refs/heads/{branch}:{old_remote}', 'origin', f'HEAD:refs/heads/{branch}'], cwd=repo, check=True)
updated = send(api + '/pulls/1750', {'body': body}, 'PATCH')
assert updated['body'] == body
mutation = 'mutation($id: ID!) { markPullRequestReadyForReview(input: {pullRequestId: $id}) { pullRequest { number isDraft url } } }'
result = send('https://api.github.com/graphql', {'query': mutation, 'variables': {'id': updated['node_id']}})
assert not result.get('errors'), result.get('errors')
ready = result['data']['markPullRequestReadyForReview']['pullRequest']
assert ready['number'] == 1750 and not ready['isDraft']
(work / '1750-ready-result.json').write_text(json.dumps({'pr': ready['url'], 'commit': git('rev-parse', 'HEAD'), 'main': main, 'summary': summary, 'draft': ready['isDraft']}), encoding='utf-8')
print(json.dumps({'pr': ready['url'], 'head': git('rev-parse', '--short', 'HEAD'), 'draft': ready['isDraft'], 'summary': summary}))
