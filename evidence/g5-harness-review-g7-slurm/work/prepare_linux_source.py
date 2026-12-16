from pathlib import Path
import subprocess

work = Path(__file__).resolve().parent
repo = work / 'linux1750-source'
assert not repo.exists()
def git(*args, cwd=None):
    subprocess.run(['git', *args], cwd=cwd, check=True)
git('clone', '--shared', '--no-checkout', '/mnt/d/github_repos/era-v5-lab', str(repo))
git('config', 'core.autocrlf', 'false', cwd=repo)
git('sparse-checkout', 'set', 'teams/02-data-b', 'teams/05-architecture', 'teams/06-performance',
    'teams/07-infrastructure', 'teams/08-monitoring', 'teams/09-evaluation', 'tools', '.github', cwd=repo)
git('checkout', '--detach', '27f608b1fc5a34cb3b1b39de095e9fb5313e18bd', cwd=repo)
git('update-ref', 'refs/remotes/upstream/main', '90a51169723f6ba3ef0f992d453798145929cce5', cwd=repo)
print('Linux source pinned to #1750 head, exact LF bytes, no production edits.')
