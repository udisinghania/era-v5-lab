import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

repo = Path(__file__).resolve().parent / "review-1479-1480"
sys.path[:0] = [str(repo / "teams/05-architecture/tests"), str(repo / "teams/08-monitoring/metrics_logger")]
from test_week2_attempt import AttemptIntegrationTests
from g5_adapter import make_writer

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

watch = load_module("contract_watch_tests", repo / "teams/08-monitoring/clickhouse/tests/test_watch_jsonl.py")
lag = load_module("contract_lag_tests", repo / "teams/08-monitoring/alarms/tests/test_eval_lag.py")
result = {}
with TemporaryDirectory() as temp:
    root = Path(temp)
    helper = AttemptIntegrationTests()
    with helper.trainer(root) as (run, committed), contextlib.redirect_stdout(io.StringIO()):
        outputs = []
        outputs.append(("first", run("first", *committed, "--checkpoint-at-start", "--stop-after", "1")))
        outputs.append(("later", run("later", *committed, "--resume-committed")))
        outputs.append(("rollback-one", run("rollback-one", *committed, "--resume-committed", "--from-step", "1")))
        outputs.append(("rollback-two", run("rollback-two", *committed, "--resume-committed", "--from-step", "0")))
    ch = watch.FakeClickHouse()
    for name, (manifest, rows, _) in outputs:
        writer = make_writer(root / name)
        for row in rows:
            writer.write(row)
        writer.close()
        path = root / name / "g8/metrics.jsonl"
        emitted = [json.loads(line) for line in path.read_text().splitlines()]
        watch.load(path, ch)
        result[name] = {
            "g5_reason": manifest["attempt"]["reason"],
            "g5_start_step": manifest["attempt"]["start_step"],
            "g5_producer_ids": len({r["attempt_id"] for r in rows}),
            "g8_has_producer_id": any("attempt_id" in r for r in emitted),
            "g8_uses_manifest_uuid": emitted[0]["attempt"] == manifest["attempt"]["id"],
            "rollback_count": emitted[0]["rollback_count"],
            "g8_new_rollback": ch.attempts[-1]["new_rollback"],
            "g8_inserted_steps": sorted({r["step"] for r in ch.metrics if r.get("attempt") == emitted[0]["attempt"]}),
        }
ch, run, restart = lag.rolled_back_run(watcher_alive=False)
old = max(ch.evals, key=lambda row: row["checkpoint_step"])
source = ch.attempts[0]["source_file"]
reached = min(b["seen_ms"] for b in ch.batches if b.get("source_file") == source and b["last_step"] >= old["checkpoint_step"])
old["loaded_ms"] = reached + 1
ch.now_ms = reached + 2
check = lag.monitor(ch, runs={lag.RUN: lag.RUN}).check(ch.now_ms)[0]
result["old_branch_score_after_retraining"] = {"expected_surviving_eval_step": 411, "observed_eval_step": check.eval_step, "old_score_step": old["checkpoint_step"]}
print(json.dumps(result, indent=2))
Path(__file__).with_name("1479-1480-contract-results.json").write_text(json.dumps(result, indent=2))
