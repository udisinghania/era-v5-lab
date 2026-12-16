from pathlib import Path
import importlib.util
from tempfile import TemporaryDirectory
base=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("rb_g8_replay",base/"g5-rollback-branch-identity/teams/08-monitoring/clickhouse/tests/test_replay_jsonl.py")
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.DRYRUN1=base/"rb-dryrun-lf.jsonl"
with TemporaryDirectory() as d:m.test_dryrun1_lines_are_copied_byte_for_byte_in_writer_flushes(Path(d))
print("G8 replay test passed with exact Git-blob LF fixture")
