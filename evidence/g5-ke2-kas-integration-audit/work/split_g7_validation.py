"""Preserve the tested G7 diff separately before restoring G5's G7 files."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

work = Path(__file__).parent
g5 = work/'g5-validation-only'
g7 = work/'kas-validation'
output = work.parent/'outputs'
report_path = g5/'teams/05-architecture/jobs/evidence/2026-11-24-kas-cuda/validation.json'
report = json.loads(report_path.read_text())
names = ['teams/07-infrastructure/ckpt/ckpt.py', 'teams/07-infrastructure/ckpt/test_provenance.py']
assert subprocess.check_output(['git','branch','--show-current'],cwd=g5,text=True).strip() == 'G5-kas-validation'
assert subprocess.check_output(['git','branch','--show-current'],cwd=g7,text=True).strip() == 'G7-cuda-checkpoint-fix'

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

for name in names:
    if digest(g5/name) != report['tested_worktree_file_sha256'][name]:
        raise RuntimeError(f'File changed since validation; preserve user edits: {name}')
if subprocess.check_output(['git','status','--porcelain'],cwd=g7):
    raise RuntimeError('Separate G7 worktree is not clean')
backup = work/'g5-g7-before-split-backup'
backup.mkdir(exist_ok=False)
all_names = [*report['tested_worktree_file_sha256'],
             'teams/05-architecture/jobs/evidence/2026-11-24-kas-cuda/validation.json']
for name in all_names:
    target = backup/name
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(g5/name,target)
(output/'g5-g7-before-split.patch').write_bytes(
    subprocess.check_output(['git','diff','--binary','HEAD','--',*all_names],cwd=g5))
patch = subprocess.check_output(['git','diff','--binary','HEAD','--',*names],cwd=g5)
if not patch:
    raise RuntimeError('No G7 patch found')
patch_path = output/'g7-windows-cuda-nccl.patch'
patch_path.write_bytes(patch)
for name in names:
    shutil.copyfile(g5/name,g7/name)
    if digest(g5/name) != digest(g7/name):
        raise RuntimeError('G7 copy verification failed')
subprocess.run(['git','diff','--check'],cwd=g7,check=True)
if subprocess.check_output(['git','diff','--binary','HEAD','--',*names],cwd=g7) != patch:
    raise RuntimeError('Separate branch diff differs from tested G7 patch')

# Check again immediately before removing only the preserved, tested changes.
for name in names:
    if digest(g5/name) != report['tested_worktree_file_sha256'][name]:
        raise RuntimeError('Source changed while splitting; stop before restoring')
subprocess.run(['git','restore','--source=HEAD','--worktree','--',*names],cwd=g5,check=True)
assert not subprocess.check_output(['git','diff','HEAD','--',*names],cwd=g5)

external = {
    'name':'Windows CUDA/NCCL checkpoint metadata guard',
    'local_branch':'G7-cuda-checkpoint-fix',
    'status':'Prepared separately locally; no external PR opened or merge assumed',
    'patch_file':'g7-windows-cuda-nccl.patch',
    'patch_sha256':hashlib.sha256(patch).hexdigest(),
    'tested_worktree_file_sha256':{name:report['tested_worktree_file_sha256'].pop(name) for name in names},
    'g7_provenance':report['tests'].pop('g7_provenance'),
    'requirement':'Required for Windows CUDA committed checkpoint creation/resume; it does not alter KAS equations or optimizer behavior.',
}
report['external_validation_dependencies'] = [external]
report['fixes'] = report['fixes'][:1]
report['tests']['g5_full_cuda']['condition'] = (
    'Historical full-suite pass with the separately prepared G7 metadata guard applied. '
    'The standalone G5 branch still encounters the existing Windows CUDA/NCCL checkpoint failure until that fix lands.'
)
report['cuda_cli']['condition'] = (
    'Uninterrupted training passed without the G7 guard. The committed step-zero/stop/resume '
    'evidence was obtained with the separate G7 guard applied; it is not a standalone Windows checkpoint pass.'
)
report['safetensors_exchange']['condition'] = (
    'The source checkpoint was created on Windows CUDA with the separately prepared G7 guard. '
    'Strict loading and weight exchange preserve the model; this does not qualify standalone Windows checkpoint creation.'
)
report['remaining'][-1] = (
    'Review/merge the separate Team 7 Windows CUDA/NCCL metadata guard before claiming standalone Windows CUDA committed-checkpoint support; validate its legacy restore job on the supported runtime.'
)
report['reproduce_tests'] = [s for s in report['reproduce_tests'] if 'teams/07-infrastructure' not in s]
report['reproduction_notes'] += (
    ' On Windows CUDA, apply the separate G7 guard before the full suite or committed checkpoint smoke; '
    'the focused KAS CUDA tests and uninterrupted training do not require it.'
)
report_path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
subprocess.run(['git','diff','--check'],cwd=g5,check=True)
print('Preserved G7 patch in',g7)
print('G5 branch now has no Team 7 source/test changes.')
