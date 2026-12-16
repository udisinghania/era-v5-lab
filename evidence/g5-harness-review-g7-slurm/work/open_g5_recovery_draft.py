"""Publish only the reviewed G5 files; G7 prototypes remain isolated."""
from pathlib import Path
import json
import subprocess
import sys
import urllib.request
import xml.etree.ElementTree as ET

work = Path(__file__).resolve().parent
repo = Path(r'D:\github_repos\era-v5-lab')
branch = 'g5-rollback-recovery-integration-tests'
files = [
    'teams/05-architecture/harness/train_week2.py',
    'teams/05-architecture/harness/week2/team7_checkpoints.py',
    'teams/05-architecture/tests/test_week2_rollback_recovery.py',
    'teams/05-architecture/tests/test_week2_rollback_history.py',
    'teams/05-architecture/docs/ROLLBACK_RECOVERY_INTEGRATION.md',
]
def git(*args):
    return subprocess.check_output(['git', *args], cwd=repo, text=True).strip()

assert git('branch', '--show-current') == branch
assert git('rev-parse', '--short=8', 'HEAD') == 'bbf49f7c'
root = ET.parse(work / '1744-g5-public-contract-prototype.xml').getroot()
suites = list(root) if root.tag == 'testsuites' else [root]
counts = {key: sum(int(s.get(key, 0)) for s in suites) for key in ('tests', 'failures', 'errors', 'skipped')}
assert counts['failures'] == counts['errors'] == 0, counts
passed = counts['tests'] - counts['skipped']
summary = f"{passed} passed, {counts['skipped']} skipped"
# Use pytest's own summary for subtests, which XML may count differently.
log = (work / '1744-g5-public-contract-prototype.log').read_text(encoding='utf-8', errors='replace')
last = next(line for line in reversed(log.splitlines()) if ' passed' in line)
validation = f'''- Before the fix, real G5 + #1744: **3 passed, 2 failed**; recovery itself worked, but quality exclusion and the logger hold were lost.
- With this G5 fix + unchanged #1744 head `8fee2f2a`: **5 passed, 4 failed** across the helper and recovery tests. Missing public metadata now causes exit 78; the recovery dependency is intentionally unresolved, not presented as green.
- With this G5 fix + #1744 + an **isolated, uncommitted G7 interface prototype** returning the active record on resume/fallback: **{last}**. This run includes the new helper/recovery tests, four existing G5 checkpoint/attempt/rollback files, G7 monitoring tests and G8 adapter tests.
- The G7 prototype is not in this PR, not merged, and not an approved distributed contract. Repeat joint validation against the actual G7 revision before marking ready.'''
body = (work / 'g5-recovery-draft-body.md').read_text(encoding='utf-8').replace('VALIDATION_PENDING', validation)
assert 'VALIDATION_PENDING' not in body
(work / 'g5-recovery-draft-body.md').write_text(body, encoding='utf-8')
doc = (work / 'ROLLBACK_RECOVERY_INTEGRATION.md').read_text(encoding='utf-8')
doc += '\n## Draft fix test results\n\n' + validation + '\n'
(repo / files[-1]).write_text(doc, encoding='utf-8', newline='\n')
for rel in files:
    data = (repo / rel).read_text(encoding='utf-8')
    assert all(s.rstrip() == s for s in data.splitlines()), rel
subprocess.run(['git', 'diff', '--check'], cwd=repo, check=True)
subprocess.run(['git', 'add', '--', *files], cwd=repo, check=True)
assert set(git('diff', '--cached', '--name-only').splitlines()) == set(files)
subprocess.run(['git', 'diff', '--cached', '--check'], cwd=repo, check=True)
subprocess.run(['git', 'commit', '-m', 'G5: preserve rollback lineage after precommit recovery'], cwd=repo, check=True)
subprocess.run([sys.executable, 'tools/pr_hygiene_check.py', '--repo', str(repo), '--base', 'bbf49f7c', '--head', 'HEAD', '--body-file', str(work / 'g5-recovery-draft-body.md')], cwd=repo, check=True)
subprocess.run(['git', 'push', '-u', 'origin', branch], cwd=repo, check=True)
r = subprocess.run(['git', 'credential', 'fill'], input='protocol=https\nhost=github.com\n\n', text=True, capture_output=True, check=True)
c = dict(x.split('=', 1) for x in r.stdout.splitlines() if '=' in x)
headers = {'User-Agent': 'Codex', 'Authorization': 'Bearer ' + c['password'], 'Content-Type': 'application/json'}
base = 'https://api.github.com/repos/theschoolofai/era-v5-lab/pulls'
query = base + '?state=open&head=udisinghania:' + branch
existing = json.load(urllib.request.urlopen(urllib.request.Request(query, headers=headers)))
assert not existing, 'An existing PR needs inspection before creating another'
payload = {'title': 'G5: draft retain rollback lineage after precommit crash', 'head': 'udisinghania:' + branch, 'base': 'main', 'draft': True, 'body': body, 'maintainer_can_modify': True}
created = json.load(urllib.request.urlopen(urllib.request.Request(base, headers=headers, data=json.dumps(payload).encode(), method='POST')))
assert created['draft']
(work / 'g5-recovery-created-pr.json').write_text(json.dumps({'number': created['number'], 'url': created['html_url'], 'head': git('rev-parse', 'HEAD'), 'validation': last}), encoding='utf-8')
print(json.dumps({'url': created['html_url'], 'draft': created['draft'], 'head': git('rev-parse', '--short', 'HEAD'), 'validation': last}))
