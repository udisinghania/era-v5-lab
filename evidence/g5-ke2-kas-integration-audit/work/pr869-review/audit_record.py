import hashlib
import json
import math
from pathlib import Path
import subprocess

here = Path(__file__).resolve().parent
record = here / 'snapshot/teams/05-architecture/results/dryrun2-1234'
m = json.loads((record/'manifest.json').read_text(encoding='utf8'))
s = json.loads((record/'summary.json').read_text(encoding='utf8'))
latest = json.loads((record/'latest.json').read_text(encoding='utf8'))
rows = [json.loads(line) for line in (record/'metrics.jsonl').read_text(encoding='utf8').splitlines() if line.strip()]
commits = [json.loads(line) for line in (record/'commits.jsonl').read_text(encoding='utf8').splitlines() if line.strip()]
train = [r for r in rows if 'train/ce_loss' in r]
val = [r for r in rows if 'val/bpb' in r]
loads = [r for r in rows if any('expert' in k for k in r)]
nonfinite = []
def check(v, path):
    if isinstance(v, float) and not math.isfinite(v):
        nonfinite.append(path)
    elif isinstance(v, dict):
        for k, x in v.items(): check(x, path + '.' + k)
    elif isinstance(v, list):
        for i, x in enumerate(v): check(x, f'{path}[{i}]')
check(rows, 'metrics')
identity_keys = ['config','artifacts','train_sha256','heldout_sha256','heldout_sources_sha256',
                 'heldout_checksum_sha256','sources','device','torch','smoke','consolidate_step_checks','bpb_policy','kas_v2']
identity = {k:m[k] for k in identity_keys}
recomputed_identity = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
repo = Path('D:/github_repos/era-v5-lab')
head = '0d3df057b7f214f43d095b76a36d59b6cc057d8a'
source_matches = {}
for name, expected in m['sources'].items():
    path = 'teams/05-architecture/harness/' + ('' if name == 'train_week2.py' else 'week2/') + name
    raw = subprocess.check_output(['git','show',f'{head}:{path}'], cwd=repo)
    lf = raw.replace(b'\r\n',b'\n')
    versions = {'git_blob':raw, 'LF':lf, 'CRLF':lf.replace(b'\n',b'\r\n')}
    source_matches[name] = [kind for kind, data in versions.items() if hashlib.sha256(data).hexdigest() == expected]
out = dict(pr_head=head, identity_sha256_matches=recomputed_identity == m['identity_sha256'],
    recomputed_identity_sha256=recomputed_identity,
    source_hash_matches_against_public_pr_tree=source_matches,
    metric_rows=len(rows), training_rows=len(train), exact_steps_1_through_1221=[r['step'] for r in train]==list(range(1,1222)),
    nonfinite_values=nonfinite, eval_steps=[r['step'] for r in val], expert_metric_rows=len(loads),
    expert_metric_keys=list(loads[0]) if loads else [],
    bpb_recalculation_max_abs=max(abs(r['val/bpb']-r['val/nll_nats']/(math.log(2)*r['val/utf8_bytes'])) for r in val),
    first_last_ce_match=train[0]['train/ce_loss']==s['first_ce'] and train[-1]['train/ce_loss']==s['last_ce'],
    final_bpb=val[-1]['val/bpb'], max_gradient_norm=max(r['gradient_norm'] for r in train),
    completed=s['status']=='COMPLETED' and s['steps']==m['config']['run']['steps']==1221,
    final_checkpoint_pointer_matches=s['team7_checkpoint_path']==latest['path']==commits[-1]['path'],
    committed_steps=[c['step'] for c in commits],
    caveat='Metadata and metric consistency checks only; checkpoint weights and original unredacted manifest are not included.')
(here/'audit_results.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
print(json.dumps(out,indent=2))
