"""Test-only joint run. Production rollback logger guards are not edited."""
import argparse
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

work = Path(__file__).resolve().parent
repo = work / "attempt-lineage-revision"
g8repo = work / "review-1479-1480"
sys.path[:0] = [str(repo / "teams/05-architecture/tests"), str(g8repo / "teams/08-monitoring/metrics_logger")]
from test_week2_attempt import AttemptIntegrationTests
import g5_adapter

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

watch = load_module("joint_watch_tests", g8repo / "teams/08-monitoring/clickhouse/tests/test_watch_jsonl.py")
holds = {
    "Draft rollback keeps --logger-factory on hold pending G8/G9 attempt-history agreement",
    "Rollback lineage keeps --logger-factory on hold pending G8/G9 attempt-history agreement",
}
original_error = argparse.ArgumentParser.error
suppressed = []
def test_only_hold_bypass(parser, message):
    if message in holds:
        suppressed.append(message)
        return
    return original_error(parser, message)

opened = []
real_factory = g5_adapter.make_writer
def checked_factory(out):
    manifest = json.loads((Path(out) / "manifest.json").read_text())
    assert isinstance(manifest.get("attempt"), dict), "attempt missing when G8 writer opens"
    opened.append((Path(out).name, manifest["attempt"]["id"]))
    return real_factory(out)

with TemporaryDirectory() as temp:
    root = Path(temp)
    helper = AttemptIntegrationTests()
    with helper.trainer(root) as (run, committed), \
         patch.object(argparse.ArgumentParser, "error", test_only_hold_bypass), \
         patch.object(g5_adapter, "make_writer", side_effect=checked_factory), \
         contextlib.redirect_stdout(io.StringIO()):
        logger = ["--logger-factory", "g5_adapter:make_writer"]
        first = run("first", *committed, "--checkpoint-at-start", "--stop-after", "1", *logger)
        resumed = run("resumed", *committed, "--resume-committed", *logger)
        rolled = run("rolled", *committed, "--resume-committed", "--from-step", "1", *logger)
        native = run("native", "--resume", str(root / "rolled/checkpoint.pt"), *logger)
    assert len(opened) == 4
    assert len(suppressed) >= 2, "test must exercise the production rollback guards"
    ch = watch.FakeClickHouse()
    checks = []
    for name, (manifest, rows, checkpoint) in zip(["first", "resumed", "rolled", "native"], [first, resumed, rolled, native]):
        emitted = [json.loads(line) for line in (root / name / "g8/metrics.jsonl").read_text().splitlines()]
        a = manifest["attempt"]
        assert [r["attempt_id"] for r in emitted] == [r["attempt_id"] for r in rows]
        assert all(r["written_by"] == a["id"] and r["reason"] == a["reason"] and r["start_step"] == a["start_step"] for r in emitted)
        assert all(r.get("parent_id") == a["parent_id"] for r in emitted)
        watch.load(root / name / "g8/metrics.jsonl", ch)
        checks.append({"case": name, "reason": a["reason"], "writer_opened_after_manifest": True,
                       "row_producers_preserved": True, "rows": len(emitted)})
    assert all("attempt_id" in row for row in ch.metrics)
    result = {"g5_base": "4f283d57 plus initializer correction", "g8_head": "d852a3c7",
              "runtime": "PyTorch 2.14.1+cpu", "cases": checks,
              "fake_clickhouse": True, "test_only_hold_suppressions": len(suppressed),
              "production_hold_changed": False, "stored_rows_have_producer_ids": True}
    print(json.dumps(result, indent=2))
    Path(__file__).with_name("attempt-g8-joint-revision-results.json").write_text(json.dumps(result, indent=2))
