from pathlib import Path
import subprocess

root = Path(__file__).resolve().parent
repo = root / 'g5-recovery-1755-actual'
assert not repo.exists(), 'Use a fresh integration checkout'
def run(args, cwd=None):
    subprocess.run(args, cwd=cwd, check=True)
run(['git', 'clone', '--shared', '--no-checkout', r'D:\github_repos\era-v5-lab', str(repo)])
run(['git', 'sparse-checkout', 'set', 'teams/05-architecture', 'teams/06-performance', 'teams/07-infrastructure', 'teams/08-monitoring', 'teams/09-evaluation', 'tools', '.github'], repo)
run(['git', 'fetch', 'https://github.com/theschoolofai/era-v5-lab.git',
     'main:refs/remotes/review/main', 'refs/pull/1750/head:refs/remotes/review/pr1750',
     'refs/pull/1755/head:refs/remotes/review/pr1755'], repo)
run(['git', 'checkout', '--detach', 'refs/remotes/review/main'], repo)
run(['git', 'merge', '--no-commit', '--no-ff', 'refs/remotes/review/pr1750', 'refs/remotes/review/pr1755'], repo)
run(['git', 'diff', '--cached', '--check'], repo)
print('Actual main + #1750 + #1755 integrated without a prototype or changes to the user branch.')
