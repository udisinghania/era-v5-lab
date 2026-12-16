"""Read-only review reproductions for canonical-run branch cuts."""
from pathlib import Path
import sys
import pytest

repo = Path(r'D:\codex-validation\pr1839-main')
sys.path.insert(0, str(repo / 'teams/08-monitoring/alarms/tests'))
import test_eval_lag as t


@pytest.mark.parametrize('inherits_history', [False, True])
def test_a_grouped_resume_alias_cannot_authorize_abandoned_main_scores(inherits_history):
    ch, now = t.two_rollbacks()
    ch.now_ms = now + 1
    if not inherits_history:
        t.late_score(ch, 1000, now + 1, 'main')
    assert t.monitor(ch, runs={t.RUN: t.RUN}).check(now + 1)[0].eval_step == 600
    ch.attempts.append({
        'run_id': t.RESUME, 'source_file': 'alias/g8/metrics.jsonl',
        'rollback_step': 800 if inherits_history else None,
        'rollback_count': 2 if inherits_history else 0,
        'new_rollback': int(inherits_history),
        'seen_ms': now, 'attempt_id': 'alias-attempt-id',
    })
    ch.batches.append({
        'run_id': t.RESUME, 'source_file': 'alias/g8/metrics.jsonl',
        'start_offset': 1001, 'end_offset': 1101, 'first_step': 1001,
        'last_step': 1100, 'lines': 100, 'seen_ms': now + 1,
    })
    result = t.monitor(ch, runs={t.RUN: t.RUN, t.RESUME: t.RUN}).check(now + 1)[0]
    assert result.eval_step == 600
