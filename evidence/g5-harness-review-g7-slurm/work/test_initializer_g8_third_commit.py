"""Real-trainer initializer metadata policy with G8's third commit.

This tests attribution/adapter ordering, not scientific initializer construction.
No rollback logger bypass is needed for these non-rollback cases.
"""
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

REPO = Path(__file__).resolve().parent / "attempt-g8-third-commit"
sys.path[:0] = [str(REPO / "teams/05-architecture/tests"), str(REPO / "teams/08-monitoring/metrics_logger")]
from test_week2_attempt import AttemptIntegrationTests
from week2.attempt import attempt_record
import train_week2
import g5_adapter

spec = importlib.util.spec_from_file_location("third_commit_watcher_tests", REPO / "teams/08-monitoring/clickhouse/tests/test_watch_jsonl.py")
watch = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = watch
spec.loader.exec_module(watch)


def test_real_trainer_initializer_missing_reason_and_subsequent_resume():
    def initializer_policy(*args, **kwargs):
        kwargs["stage_initializer"] = True
        return attempt_record(*args, **kwargs)
    opened = []
    factory = g5_adapter.make_writer
    def checked_factory(out):
        a = json.loads((Path(out) / "manifest.json").read_text())["attempt"]
        if Path(out).name == "initializer":
            assert "reason" not in a
        opened.append(Path(out).name)
        return factory(out)
    with TemporaryDirectory() as temp:
        root = Path(temp)
        helper = AttemptIntegrationTests()
        with helper.trainer(root) as (run, committed), patch.object(g5_adapter, "make_writer", side_effect=checked_factory):
            logger = ["--logger-factory", "g5_adapter:make_writer"]
            first = run("source", *committed, "--checkpoint-at-start", "--stop-after", "1", *logger)
            with patch.object(train_week2, "attempt_record", side_effect=initializer_policy):
                stage = run("initializer", "--resume", str(root / "source/checkpoint.pt"), *logger)
            resumed = run("resume", "--resume", str(root / "initializer/checkpoint.pt"), *logger)
        a, b, c = [entry[0]["attempt"] for entry in (first, stage, resumed)]
        assert "reason" not in b
        assert b["parent_id"] == a["id"] and b["start_step"] == 1
        assert stage[2]["attempt"] == b
        assert stage[1][:len(first[1])] == first[1]
        assert {row["attempt_id"] for row in stage[1][len(first[1]):]} == {b["id"]}
        assert c["reason"] == "resume" and c["parent_id"] == b["id"]
        assert resumed[1] == stage[1]
        emitted = [json.loads(line) for line in (root / "initializer/g8/metrics.jsonl").read_text().splitlines()]
        assert all("reason" not in row for row in emitted)
        assert [row["attempt_id"] for row in emitted] == [row["attempt_id"] for row in stage[1]]
        assert all(row["written_by"] == b["id"] and row["parent_id"] == a["id"] and row["start_step"] == 1 for row in emitted)
        ch = watch.FakeClickHouse()
        for name in ("source", "initializer", "resume"):
            watch.load(root / name / "g8/metrics.jsonl", ch)
        assert ch.attempts[1]["attempt_id"] == b["id"]
        assert ch.attempts[1]["reason"] == ""
        assert ch.attempts[1]["parent_id"] == a["id"]
        assert ch.attempts[2]["reason"] == "resume"
        assert all(row["attempt_id"] == (a["id"] if row["step"] <= 1 else b["id"]) for row in ch.metrics)
        assert opened == ["source", "initializer", "resume"]
        result = {"g5":"bd107445", "g8":"5ed623b8", "runtime":"2.14.1+cpu", "initializer_reason":"absent",
                  "producer_ids_preserved":True, "writer_open_after_manifest":True, "watcher_reason":"",
                  "subsequent_resume_parent_correct":True, "fake_clickhouse":True, "logger_hold_bypassed":False,
                  "scope":"real trainer with injected initializer metadata policy; not full scientific initialization"}
        Path(__file__).with_name("initializer-g8-third-commit-results.json").write_text(json.dumps(result,indent=2))
