from pathlib import Path
import subprocess, json, urllib.request

root = Path(__file__).resolve().parent
r = subprocess.run(['git', 'credential', 'fill'], input='protocol=https\nhost=github.com\n\n', text=True, capture_output=True, check=True)
c = dict(x.split('=', 1) for x in r.stdout.splitlines() if '=' in x)
h = {'User-Agent': 'Codex', 'Authorization': 'Bearer ' + c['password'], 'Content-Type': 'application/json'}
url = 'https://api.github.com/repos/theschoolofai/era-v5-lab/pulls/1694'
p = json.load(urllib.request.urlopen(urllib.request.Request(url, headers=h)))
body = p['body']
(root / '1694-body-before-clarification.md').write_text(body, encoding='utf-8')
start = body.index('## Validation\n')
end = body.index('## Review and rollout boundary', start)
validation = '''## Validation

Base `5981d93e`; PyTorch 2.14.1+cpu. The real G5/G7/G9/G8 metadata-handoff test passes. All G5 tests passed in the broader run.

The broader G7/G8 checks were not fully green: failures included a Windows signal limitation, platform/path fixtures and an existing Team 2 fixture failure. Exact counts, reproductions and limitations are recorded in [the proposal document](teams/05-architecture/docs/ROLLBACK_BRANCH_IDENTITY_PROPOSAL.md).

G8's late-abandoned-score xfail remains pending its eval-lag filter change. The full G7 distributed/backend matrix, GPU execution and live services were not exercised. These results do not establish production acceptance.

'''
body = body[:start] + validation + body[end:]
marker = '\nThe production rollback logger hold'
pending = '''
Pending review and follow-up:

- **G5:** review the rollback continuation behavior and source-hash rollout boundary.
- **G7:** confirm the existing `new_branch` restore interface and subsequent resume behavior; no G7 production-code change is proposed here.
- **G8:** consume `checkpoint_branch` in eval-lag filtering and close #1643's late-abandoned-score xfail.
- **G9:** confirm branch propagation through the eval watcher; local coverage exercises its checkpoint metadata reader, not live model evaluation.

'''
assert marker in body
body = body.replace(marker, '\n' + pending.strip() + '\n' + marker, 1)
body = body.replace('N`:\n-', 'N`:\n\n-').replace('It checks:\n-', 'It checks:\n\n-')
(root / '1694-body-clarified.md').write_text(body, encoding='utf-8')
out = json.load(urllib.request.urlopen(urllib.request.Request(url, data=json.dumps({'body': body}).encode(), headers=h, method='PATCH')))
assert out['body'] == body
print(json.dumps({'url': out['html_url'], 'draft': out['draft'], 'updated': True}))
