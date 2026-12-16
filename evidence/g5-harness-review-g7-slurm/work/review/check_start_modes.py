import importlib.util
import json
from pathlib import Path
import sys
import tempfile

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here / 'repo/teams/07-infrastructure'))
spec = importlib.util.spec_from_file_location('review_queue', here / 'pr820-job_queue.py')
queue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue)
with tempfile.TemporaryDirectory(dir=here) as tmp:
    root = Path(tmp)
    assert queue.start_mode(str(root), 'r1', tries=1) == 'fresh'
    assert not (root / 'r1').exists()
    run = root / 'r1'
    run.mkdir()
    (run / 'latest.json').write_text(json.dumps({'epoch': 1, 'path': None, 'step': None}))
    assert queue.start_mode(str(root), 'r1', tries=1) == 'claimed_only'
    candidate = {'step': 0, 'branch': 'main', 'path': 'main/step_0-e1'}
    (run / candidate['path']).mkdir(parents=True)
    manifest = {'step': 0, 'files': {}, 'env': {}, 'keys': {}, 'world_size': 1,
                'state_digest': 'digest', 'probe_loss': {}, 'frozen': {}, 'tokens': 0, 'next_batch': {}}
    (run / candidate['path'] / 'MANIFEST.json').write_text(json.dumps(manifest))
    (run / 'commits.jsonl').write_text(json.dumps(candidate) + '\n')
    assert queue.start_mode(str(root), 'r1', tries=1) == 'resume'
    (run / 'latest.json').write_text(json.dumps(dict(candidate, epoch=2)))
    assert queue.start_mode(str(root), 'r1', tries=1) == 'resume'
    (run / 'commits.jsonl').write_text('not-json\n')
    try:
        queue.start_mode(str(root), 'r1', tries=1)
        raise AssertionError('malformed history accepted')
    except OSError:
        pass
    try:
        queue.start_mode(str(root / 'missing'), 'r1', tries=1)
        raise AssertionError('missing store accepted')
    except OSError:
        pass
print('6 start-mode checks passed: fresh, claim-only, history resume, pointer resume, malformed history, missing root')
