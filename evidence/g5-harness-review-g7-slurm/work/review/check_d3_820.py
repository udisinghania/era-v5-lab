import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

repo = Path(r'D:\github_repos\era-v5-lab')
sys.path[:0] = [str(repo / 'teams/05-architecture/harness'), str(repo / 'teams/07-infrastructure')]
from ckpt.store import LocalStore
from week2.precommit import LocalOwnerGuard, claim_initial_state

spec = importlib.util.spec_from_file_location('pr820_queue', Path(__file__).with_name('pr820-job_queue.py'))
queue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue)
with TemporaryDirectory() as tmp:
    root = Path(tmp)
    assert queue.start_mode(str(root), 'd3-test', tries=1) == 'fresh'
    store = LocalStore(str(root / 'd3-test'))
    with LocalOwnerGuard(store.root) as guard:
        claim_initial_state(SimpleNamespace(store=store, epoch=None, _ptr_ver=None), guard,
                            identity_sha256='fixture')
        assert queue.start_mode(str(root), 'd3-test', tries=1) == 'claimed_only'
    with LocalOwnerGuard(store.root) as guard:
        claim_initial_state(SimpleNamespace(store=store, epoch=None, _ptr_ver=None), guard,
                            identity_sha256='fixture', recovering=True)
        assert queue.start_mode(str(root), 'd3-test', tries=1) == 'claimed_only'
print('PR #820 start-mode accepts D3 metadata and retains its claim-only hold until launcher policy changes.')
