"""Linux driver: actual sbatch + queue supervisor, fake Slurm, real CUDA G5 fixture.

The fake srun bridges local Linux launcher Python to existing Windows CUDA Python.
This is a local integration check, not a production launcher or Slurm acceptance.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

work = Path(__file__).resolve().parent
repo = work / "d3-d4-combined-1202"
g7 = repo / "teams/07-infrastructure"
root = Path(tempfile.mkdtemp(prefix="launcher-chain-", dir=work))
bin_dir = root / "bin"
bin_dir.mkdir()

def windows(path):
    value = str(path)
    assert value.startswith("/mnt/") and value[6] == "/", value
    return value[5].upper() + ":/" + value[7:]

gpu_python = "/mnt/c/Users/udisi/miniforge3/python.exe"
wrapper = work / "launcher-trainer-fixture/train_week2.py"
srun = bin_dir / "srun"
srun.write_text("#!/usr/bin/python3\n" + '''import json, os, subprocess, sys
from pathlib import Path
args = sys.argv[1:]
index = next(i for i, value in enumerate(args) if value.endswith('train_week2.py'))
def convert(value):
    if value.startswith('/mnt/'):
        return value[5].upper() + ':/' + value[7:]
    if '=' in value:
        key, val = value.split('=', 1)
        if val.startswith('/mnt/'):
            return key + '=' + convert(val)
    return value
record = Path(os.environ['CHAIN_RECORD'])
record.write_text(json.dumps(args))
env = dict(os.environ)
for key in ('V5_EVENTS_DIR', 'V5_RUNS_DIR', 'V5_HEARTBEAT_FILE', 'TORCH_NCCL_DEBUG_INFO_TEMP_FILE'):
    if key in env:
        env[key] = convert(env[key])
env['PYTHONPATH'] = env['WINDOWS_TEST_DEPS']
env['PYTHONDONTWRITEBYTECODE'] = '1'
# WSL only forwards explicitly listed custom variables to Windows processes.
env['WSLENV'] = ':'.join(key for key in env if key not in ('PATH', 'HOME', 'WSLENV'))
cmd = [os.environ['WINDOWS_GPU_PYTHON'], convert(args[index]), *map(convert, args[index + 1:])]
raise SystemExit(subprocess.run(cmd, env=env).returncode)
''')
srun.chmod(0o755)
scontrol = bin_dir / "scontrol"
scontrol.write_text('#!/bin/bash\n[[ "$1 $2" == "show hostnames" ]] && echo node1\nexit 0\n')
scontrol.chmod(0o755)

script = root / "mainrun.sbatch"
script.write_text((g7 / "slurm/mainrun.sbatch").read_text()
                  .replace("/opt/venv/bin/python", sys.executable)
                  .replace("/opt/v5", str(g7)))
inputs = root / "inputs"
inputs.mkdir()
for name in ("config.yaml", "runtime.yaml", "resolution.yaml", "tokenizer.json", "bytes.npz"):
    (inputs / name).write_text("{}")
(inputs / "train.jsonl").write_text(json.dumps({"text": "aaaa"}) + "\n")
slices = ["en", "code", "math", "sci", "hi", "bn", "ta", "te", "kn", "ml", "mr", "gu", "pa", "or", "as"]
heldout = [{"id": f"doc-{i}", "text": "bbbb" + "c" * i} for i in range(15)]
(inputs / "heldout.jsonl").write_text("".join(json.dumps(row) + "\n" for row in heldout))
(inputs / "sources.jsonl").write_text("".join(json.dumps({"id": row["id"], "text_sha256": hashlib.sha256(row["text"].encode()).hexdigest(), "slice": name}) + "\n" for row, name in zip(heldout, slices)))
heldout_sha = hashlib.sha256((inputs / "heldout.jsonl").read_bytes()).hexdigest()
(inputs / "heldout.sha256").write_text(heldout_sha + "  heldout.jsonl\n")
(inputs / "report.json").write_text(json.dumps({"heldout_sha256": heldout_sha, "matches": 0, "fingerprint_set_id": "LOCAL_FIXTURE_ONLY", "scope": "full", "docs_checked": 15}))
args = {"config": "config.yaml", "runtime": "runtime.yaml", "resolution": "resolution.yaml", "tokenizer": "tokenizer.json", "byte-table": "bytes.npz", "train-data": "train.jsonl", "heldout-data": "heldout.jsonl", "heldout-sources": "sources.jsonl", "heldout-sha256": "heldout.sha256", "heldout-report": "report.json"}
argsfile = root / "mainrun.args"
argsfile.write_text("\n".join([*(f"--{key}={inputs / value}" for key, value in args.items()), "--tokenizer-release=frozen-p1536", "--seed=7", "--logger-factory=g5_adapter:make_writer"]) + "\n")
(root / "store").mkdir()
env = {**os.environ, "PATH": f"{bin_dir}:/usr/bin:/bin", "RUN_ID": "chain", "SLURM_JOB_ID": "42", "SLURM_RESTART_COUNT": "0", "SLURM_JOB_NODELIST": "node1", "SLURM_NTASKS": "1", "SLURM_NTASKS_PER_NODE": "1", "SLURM_JOB_NUM_NODES": "1", "SLURM_GPUS_ON_NODE": "8", "V5_TRAINER": "week2", "V5_TRAIN_SCRIPT": str(wrapper), "V5_TRAIN_ARGS_FILE": str(argsfile), "V5_REMOTE_ROOT": str(root / "store"), "V5_OUT_ROOT": str(root / "out"), "V5_EVENTS_DIR": str(root / "events"), "V5_RUNS_DIR": str(root / "notes"), "CHAIN_RECORD": str(root / "srun.json"), "WINDOWS_GPU_PYTHON": gpu_python, "WINDOWS_TEST_DEPS": windows(work / "d3-test-deps"), "COMBINED_REPO_WINDOWS": windows(repo), "PYTHONDONTWRITEBYTECODE": "1"}

results = []
def launch(name, **updates):
    attempt_env = {**env, **updates}
    result = subprocess.run(["bash", str(script)], env=attempt_env, capture_output=True, text=True, timeout=150)
    (root / f"{name}.stdout").write_text(result.stdout)
    (root / f"{name}.stderr").write_text(result.stderr)
    return result

fresh = launch("fresh")
assert fresh.returncode == 0, (fresh.returncode, fresh.stderr[-6000:])
fresh_out = root / "out/chain/42.0/train"
summary = json.loads((fresh_out / "summary.json").read_text())
assert summary["steps"] == 3 and not summary["eligible_for_quality_comparison"]
commits = [json.loads(line) for line in (root / "store/chain/commits.jsonl").read_text().splitlines()]
assert commits[0]["step"] == 0 and commits[0]["reason"] == "start"
argv = json.loads((root / "out/chain/42.0/actual-trainer-argv.json").read_text())
assert "--checkpoint-at-start" in argv and "--resume-committed" not in argv
assert argv[argv.index("--watchdog-s") + 1] == "600"
assert argv[argv.index("--checkpoint-interval-s") + 1] == "600"
assert argv[argv.index("--device") + 1] == "cuda"
results.append({"case": "fresh_real_cuda_trainer", "exit": fresh.returncode, "initial_commit": 0})

resume = launch("resume", SLURM_JOB_ID="43", SLURM_RESTART_COUNT="1")
assert resume.returncode == 0, (resume.returncode, resume.stderr[-6000:])
resume_out = root / "out/chain/43.1/train"
resume_summary = json.loads((resume_out / "summary.json").read_text())
assert resume_summary["final_model_sha256"] == summary["final_model_sha256"]
argv = json.loads((root / "out/chain/43.1/actual-trainer-argv.json").read_text())
assert "--resume-committed" in argv and "--checkpoint-at-start" not in argv
for directory in (fresh_out, resume_out):
    assert (directory / "metrics.jsonl").is_file()
    rows = [json.loads(line) for line in (directory / "g8/metrics.jsonl").read_text().splitlines()]
    assert [row["step"] for row in rows] == [0, 1, 2, 3]
    assert all(row["run_id"] == "chain" for row in rows)
results.append({"case": "committed_resume_real_cuda_trainer", "exit": resume.returncode, "same_final_model": True, "per_attempt_metrics": True})

# Production rollback remains explicitly disabled in G7's allowlist.
original_args = argsfile.read_text()
argsfile.write_text(original_args + "--from-step=0\n")
(root / "srun.json").unlink()
blocked = launch("rollback-routing-held", SLURM_JOB_ID="45")
assert blocked.returncode == 78 and not (root / "srun.json").exists(), blocked.stderr
assert "do not support --from-step" in blocked.stderr
results.append({"case": "rollback_launcher_not_enabled", "exit": 78, "trainer_not_started": True})
argsfile.write_text(original_args)

claim = root / "store/abandoned"
claim.mkdir()
(claim / "latest.json").write_text(json.dumps({"epoch": 1, "path": None, "step": None, "branch": None}))
(root / "srun.json").unlink(missing_ok=True)
held = launch("claimed-only", RUN_ID="abandoned", SLURM_JOB_ID="44")
assert held.returncode == 78 and not (root / "srun.json").exists(), held.stderr
events = [json.loads(line) for path in (root / "events").glob("*.jsonl") for line in path.read_text().splitlines()]
assert any(row["event"] == "job.held" and row["run_id"] == "abandoned" and row["cause"] == "startup_check_failed" for row in events)
results.append({"case": "claimed_only_launcher_hold", "exit": 78, "trainer_not_started": True, "job_held_event": True})
# Validate the new gate without enabling its intentionally disabled routing.
for name, state in (("active", "RUNNING"), ("ended", "COMPLETED"), ("unknown", "WEIRD")):
    (claim / "latest.json").write_text(json.dumps({"epoch": 1, "path": None, "step": None, "branch": None, "job": "7"}))
    pointer_before = (claim / "latest.json").read_bytes()
    sacct = bin_dir / "sacct"
    sacct.write_text("#!/bin/bash\nprintf '7|" + state + "\\n'\n")
    sacct.chmod(0o755)
    answer = launch("owner-" + name, RUN_ID="abandoned", SLURM_JOB_ID="44")
    assert answer.returncode == 78 and not (root / "srun.json").exists(), answer.stderr
    assert (claim / "latest.json").read_bytes() == pointer_before
    expected = "job 7 has ended" if state == "COMPLETED" else "job 7 is not confirmed ended"
    assert expected in answer.stderr, answer.stderr
    results.append({"case": "owner_" + name, "exit": 78, "trainer_not_started": True, "pointer_unchanged": True})
answer = launch("owner-same-job", RUN_ID="abandoned", SLURM_JOB_ID="7", SLURM_RESTART_COUNT="1")
assert answer.returncode == 78 and "claim was made by this job (7)" in answer.stderr, answer.stderr
assert not (root / "srun.json").exists()
results.append({"case": "owner_same_job", "exit": 78, "trainer_not_started": True})

assert len([row for row in events if row["event"] == "job.ended" and row.get("exit") == 0]) == 2
report = {"main": "d8b31175", "d3_local": "8f869e4e", "d4_local": "4aef51e2", "fixture_only": True, "slurm_mocked": True, "linux_to_windows_cuda_bridge": True, "results": results, "root": str(root)}
(root / "result.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
