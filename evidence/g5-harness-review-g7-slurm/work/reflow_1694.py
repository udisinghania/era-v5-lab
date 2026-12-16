from pathlib import Path
import re, json, subprocess, urllib.request

root = Path(__file__).resolve().parent
repo = Path(r'D:\github_repos\era-v5-lab')
assert subprocess.check_output(['git', 'branch', '--show-current'], cwd=repo, text=True).strip() == 'g5-rollback-branch-identity'
assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=repo, text=True).strip()
r = subprocess.run(['git', 'credential', 'fill'], input='protocol=https\nhost=github.com\n\n', text=True, capture_output=True, check=True)
c = dict(x.split('=', 1) for x in r.stdout.splitlines() if '=' in x)
h = {'User-Agent': 'Codex', 'Authorization': 'Bearer ' + c['password'], 'Content-Type': 'application/json'}
url = 'https://api.github.com/repos/theschoolofai/era-v5-lab/pulls/1694'
p = json.load(urllib.request.urlopen(urllib.request.Request(url, headers=h)))

def flow(s):
    out, buf = [], []
    def flush():
        if buf:
            out.append(' '.join(x.strip() for x in buf))
            buf.clear()
    for line in s.splitlines():
        if not line.strip():
            flush()
            out.append('')
        elif re.match(r'^(#{1,6} |Name:|Team:|[-*] |\d+\. )', line):
            flush()
            if re.match(r'^([-*] |\d+\. )', line):
                buf.append(line)
            else:
                out.append(line)
        else:
            buf.append(line)
    flush()
    result = '\n'.join(out).rstrip() + '\n'
    assert s.split() == result.split(), 'Content changed'
    return result

before = p['body']
after = flow(before)
(root / '1694-body-before-reflow.md').write_text(before, encoding='utf-8')
(root / '1694-body-reflowed.md').write_text(after, encoding='utf-8')
doc = repo / 'teams/05-architecture/docs/ROLLBACK_BRANCH_IDENTITY_PROPOSAL.md'
original = doc.read_text(encoding='utf-8')
doc.write_text(flow(original), encoding='utf-8', newline='\n')
subprocess.run(['git', 'diff', '--check'], cwd=repo, check=True)
subprocess.run(['git', 'add', '--', str(doc)], cwd=repo, check=True)
subprocess.run(['git', 'commit', '-m', 'Reflow rollback proposal Markdown for natural rendering'], cwd=repo, check=True)
subprocess.run(['git', 'push', 'origin', 'g5-rollback-branch-identity'], cwd=repo, check=True)
updated = json.load(urllib.request.urlopen(urllib.request.Request(url, data=json.dumps({'body': after}).encode(), headers=h, method='PATCH')))
assert updated['body'] == after
print(json.dumps({'url': updated['html_url'], 'draft': updated['draft'], 'word_content_unchanged': True, 'commit': subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], cwd=repo, text=True).strip()}))
