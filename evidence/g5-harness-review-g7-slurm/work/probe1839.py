import json
from pathlib import Path
import sys

repo = Path(r'D:\codex-validation\pr1839-main')
sys.path.insert(0, str(repo / 'teams/08-monitoring/alarms/tests'))
import test_eval_lag as t

ch, now = t.two_rollbacks()
t.late_score(ch, 1000, now + 1, 'main')
ch.now_ms = now + 1
plain = t.monitor(ch, runs={t.RUN: t.RUN}).check(now + 1)[0].eval_step
ch.attempts.append({'run_id': t.RESUME, 'source_file': 'alias/g8/metrics.jsonl',
                    'rollback_step': None, 'rollback_count': 0, 'new_rollback': 0,
                    'seen_ms': now, 'attempt_id': 'alias-resume-id'})
ch.batches.append({'run_id': t.RESUME, 'source_file': 'alias/g8/metrics.jsonl',
                   'start_offset': 1001, 'end_offset': 1101, 'first_step': 1001,
                   'last_step': 1100, 'lines': 100, 'seen_ms': now + 1})
grouped = t.monitor(ch, runs={t.RUN: t.RUN, t.RESUME: t.RUN}).check(now + 1)[0].eval_step
print(json.dumps({'same_run_eval_step': plain, 'grouped_resume_alias_eval_step': grouped,
                  'expected_without_abandoned_score': 600}))

ch, now = t.two_rollbacks()
ch.now_ms = now + 1
ch.attempts.append({'run_id': t.RESUME, 'source_file': 'alias-inherited/g8/metrics.jsonl',
                    'rollback_step': 800, 'rollback_count': 2, 'new_rollback': 1,
                    'seen_ms': now, 'attempt_id': 'alias-inherited-id'})
ch.batches.append({'run_id': t.RESUME, 'source_file': 'alias-inherited/g8/metrics.jsonl',
                   'start_offset': 1001, 'end_offset': 1101, 'first_step': 1001,
                   'last_step': 1100, 'lines': 100, 'seen_ms': now + 1})
inherited = t.monitor(ch, runs={t.RUN: t.RUN, t.RESUME: t.RUN}).check(now + 1)[0].eval_step
print(json.dumps({'grouped_alias_with_inherited_rollback_count_eval_step': inherited,
                  'expected_without_abandoned_score': 600}))
