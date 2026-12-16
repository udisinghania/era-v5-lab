from pathlib import Path
import json
import subprocess
import sys
import urllib.request
import xml.etree.ElementTree as ET

work = Path(__file__).resolve().parent
repo = Path(r'D:\github_repos\era-v5-lab')
branch = 'g5-rollback-recovery-integration-tests'
old_head = '13543c01dd6bfa3a33c3399c092db61196720df4'
g7_head = '88ca7a3d5e8969475a0cf19c95b10575cf4f1ac0'
main = '2d06ead74c6aed06d53de978e9199d5500dceaea'
def git(*args):
    return subprocess.check_output(['git', *args], cwd=repo, text=True).strip()
assert git('branch', '--show-current') == branch
assert git('rev-parse', 'HEAD') == old_head
assert not git('status', '--porcelain')
root = ET.parse(work / '1750-1755-actual-validation.xml').getroot()
suites = list(root) if root.tag == 'testsuites' else [root]
assert not any(int(s.get('failures', 0)) or int(s.get('errors', 0)) for s in suites)
log = (work / '1750-1755-actual-validation.log').read_text(encoding='utf-8', errors='replace')
summary = next(s for s in reversed(log.splitlines()) if ' passed' in s)
r = subprocess.run(['git', 'credential', 'fill'], input='protocol=https\nhost=github.com\n\n', text=True, capture_output=True, check=True)
c = dict(x.split('=', 1) for x in r.stdout.splitlines() if '=' in x)
h = {'User-Agent': 'Codex', 'Authorization': 'Bearer ' + c['password'], 'Content-Type': 'application/json'}
api = 'https://api.github.com/repos/theschoolofai/era-v5-lab'
def get(path):
    return json.load(urllib.request.urlopen(urllib.request.Request(api + path, headers=h)))
def send(path, data, method):
    return json.load(urllib.request.urlopen(urllib.request.Request(api + path, headers=h, data=json.dumps(data).encode(), method=method)))
p = get('/pulls/1750')
g7 = get('/pulls/1755')
assert p['head']['sha'] == old_head and p['draft']
assert g7['head']['sha'] == g7_head, 'G7 head changed: inspect before updating evidence'
dependency = 'merged' if g7['merged'] else 'open, not merged'
body = p['body']
(work / '1750-body-before-actual-validation.md').write_text(body, encoding='utf-8')
start = body.index('## G7 dependency')
end = body.index('## Validation', start)
body = body[:start] + f'''## G7 dependency — keep draft

#1744 is merged. #1755 implements the public restore interface this PR needs: `info["rollback"]` on explicit rollback, ordinary resume and fallback (`None` otherwise), including `source_path`, `from_step` and `branch`. It broadcasts the pointer reading and record for cross-rank consistency. Tested head: `88ca7a3d`; status at validation update: **{dependency}**.

G7 continues to own shared launcher/restore candidate selection, fencing after all ranks restore, pointer persistence, safe fallback and exact branch naming. No G7 implementation is included here. The agreed `rollback-<attempt ID>` naming from #1694 stays unchanged.

''' + body[end:]
start = body.index('## Validation')
end = body.index('The new tests hard-terminate', start)
body = body[:start] + f'''## Validation — actual published revisions, 9 December 2026

Isolated combination of main `2d06ead7`, this PR's code `13543c01`, and **actual #1755 head `88ca7a3d`**. No prototype or test-only G7 interface patch was used.

- **{summary}**; no failures. The two skips are CUDA-only.
- All five real-G5 crash/recovery cases pass: ordinary resume, safe corrupted-target fallback, exit 78 with no allowed checkpoint, quality exclusion across subsequent committed/native resumes, and the logger hold before writer opening.
- The run also includes rollback-history helper tests, four existing G5 checkpoint/attempt/rollback files, G7 monitoring tests and G8 adapter tests, including the existing G5/G7/G9/G8 metadata-handoff test.
- Explicit rollback values are unchanged: `completed = info["step"]` and `tokens = info["tokens"]` immediately after restore, before event creation. Existing real AdamW/Muon tests check the event's source path and token count against restored history.

This supersedes the prototype evidence for the joint interface. Historical failure/prototype results remain in the integration note. It does not mean main alone has #1755's interface or establish distributed/production approval.

''' + body[end:]
body = body.replace('**G7:** agree/implement the public record on ordinary resume/fallback and validate cross-rank consistency.', '**G7:** review and land #1755; its separate multi-rank tests cover the public-record consistency contract.')
body = body.replace('The record must expose', 'The record must expose')
body = body.replace('#1744 owns the separate reshard naming coverage; a prototype test is not evidence that its interface has landed.', '#1744 owns the separate reshard naming coverage; local one-process testing does not reproduce G7\'s distributed coverage.')
(work / '1750-body-actual-validation.md').write_text(body, encoding='utf-8')
doc = repo / 'teams/05-architecture/docs/ROLLBACK_RECOVERY_INTEGRATION.md'
text = doc.read_text(encoding='utf-8')
text += f'''
## Actual published interface validation — 9 December 2026

Current main `{main}`, G5 code `{old_head}`, and actual G7 #1755 `{g7_head}` combined cleanly in a fresh isolated checkout. No prototype was applied. Result: **{summary}**, no failures; the two skips are CUDA-only. Coverage is the nine new helper/recovery tests, four existing G5 checkpoint/attempt/rollback test files, G7 monitoring tests and G8 adapter tests. The existing real G5/G7/G9/G8 metadata-handoff test is included. This is focused validation, not the complete team suites.

All five recovery cases now pass with the published interface, including the subsequent committed/native resume checks and refusal to open the external writer. This supersedes the prototype for joint-interface evidence. #1755 was {dependency} at this update; keep this PR draft pending the actual dependency landing and remaining G5/G8 reviews. The logger hold remains.

Explicit rollback step/token values are equivalent to the previous code: immediately after restore, `completed = info["step"]` and `tokens = info["tokens"]`, before the event is created. Existing AdamW/Muon rollback integration tests compare the source path and event token count to restored history. No extra trainer change was required for this review point.

Runtime remains Windows, one CPU process, PyTorch 2.14.1+cpu. GPU/distributed/S3/Slurm/live ClickHouse paths and production acceptance were not tested. G7's separate multi-rank tests are reported on #1755, not claimed as our local result. No compatibility bypass or change to the agreed rollout boundary is introduced.
'''
doc.write_text(text, encoding='utf-8', newline='\n')
subprocess.run(['git', 'add', '--', str(doc)], cwd=repo, check=True)
assert git('diff', '--cached', '--name-only') == str(doc.relative_to(repo)).replace('\\', '/')
subprocess.run(['git', 'diff', '--cached', '--check'], cwd=repo, check=True)
subprocess.run(['git', 'commit', '-m', 'G5: record joint validation with published G7 rollback interface'], cwd=repo, check=True)
subprocess.run([sys.executable, 'tools/pr_hygiene_check.py', '--repo', str(repo), '--base', old_head, '--head', 'HEAD', '--body-file', str(work / '1750-body-actual-validation.md')], cwd=repo, check=True)
subprocess.run(['git', 'push', 'origin', branch], cwd=repo, check=True)
updated = send('/pulls/1750', {'body': body}, 'PATCH')
assert updated['draft'] and updated['body'] == body
marker = '<!-- g5-1750-1755-joint-validation-88ca7a3d -->'
comment = f'''{marker}
@theschoolofai Re-ran against main `2d06ead7` + #1750 code `13543c01` + actual #1755 `88ca7a3d`, in a fresh isolated checkout with no prototype: **{summary}**; no failures, two CUDA-only skips.

All five new real-G5 recovery cases pass, including corrupted-checkpoint fallback, exit 78 when nothing allowed is usable, permanent rollback exclusion through the next committed/native resume, and the external-logger hold before writer opening. Existing focused G5 checkpoint/attempt/rollback, G7 monitoring and G8 adapter checks are included, along with the G9 metadata handoff.

On the explicit step/token question: the trainer assigns `completed = info["step"]` and `tokens = info["tokens"]` immediately after restore, before constructing the event. Reading those same values in the helper is equivalent; existing real AdamW/Muon tests verify the event's source path and token count against the restored checkpoint history.

Updated the description and integration note with the actual-revision evidence. #1755 supplies the missing interface and is currently **{dependency}**; this does not claim main alone passes without it. #1750 remains draft pending that dependency and the remaining G5/G8 review. The logger hold remains. This is one-CPU-process evidence, not a distributed or production approval.'''
comments = get('/issues/1750/comments?per_page=100')
existing = next((x for x in comments if marker in x.get('body', '')), None)
posted = existing or send('/issues/1750/comments', {'body': comment}, 'POST')
(work / '1750-actual-validation-update.json').write_text(json.dumps({'pr': updated['html_url'], 'comment': posted['html_url'], 'commit': git('rev-parse', 'HEAD'), 'summary': summary}), encoding='utf-8')
print(json.dumps({'pr': updated['html_url'], 'draft': updated['draft'], 'comment': posted['html_url'], 'commit': git('rev-parse', '--short', 'HEAD'), 'summary': summary}))
