"""Audit actual recovered outputs before the existing fixtures remove them."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

repo = Path(r'D:\github_repos\era-v5-lab')
sys.path[:0] = [str(repo / 'teams/05-architecture/tests'), str(repo / 'teams/05-architecture/harness')]
import train_week2
from validate_week2_run import validate
from test_week2_team7_checkpoints import Team7CheckpointTests

original = train_week2.main
audited = []


def audit():
    result = original()
    out = Path(sys.argv[sys.argv.index('--out') + 1])
    manifest = json.loads((out / 'manifest.json').read_text())
    if 'precommit_recovery' in manifest:
        evidence = validate(out, trusted_checkpoint=True)
        assert evidence['valid'], evidence['errors']
        assert evidence['checkpoint_checked']
        assert not evidence['quality_ready']  # toy smoke evidence must remain ineligible
        summary = json.loads((out / 'summary.json').read_text())
        metrics = [json.loads(line) for line in (out / 'g8/metrics.jsonl').read_text().splitlines()]
        assert [row['step'] for row in metrics] == list(range(summary['steps'] + 1))
        assert {row['run_id'] for row in metrics} == {manifest['run_id']}
        audited.append(manifest['optimizer'])
    return result


with patch.object(train_week2, 'main', audit):
    result = unittest.TextTestRunner().run(unittest.TestSuite([
        Team7CheckpointTests('test_precommit_recovery_preserves_initialization_and_resumes')]))
assert result.wasSuccessful()
assert len(audited) == 2
print('Actual AdamW and Muon recovered outputs: validator identity/checkpoint checks and G8 run/step continuity passed.')
