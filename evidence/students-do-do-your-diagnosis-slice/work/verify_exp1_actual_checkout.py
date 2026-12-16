from pathlib import Path
import subprocess,sys,os,json,hashlib,platform,importlib.metadata
team=Path("D:/github_repos/era-v5-lab/teams/05-architecture")
ev=Path("outputs/g5-exp1-cpu-job-evidence-a163b14-2026-11-04").resolve();ev.mkdir(exist_ok=False)
env=os.environ.copy();env["PYTHONPATH"]=str(Path("work/pytest_runtime").resolve());env["OMP_NUM_THREADS"]="1";env["MKL_NUM_THREADS"]="1";env["PYTHONDONTWRITEBYTECODE"]="1"
commands=[]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(name,args,ok=True):
 command=[sys.executable,*map(str,args)];commands.append({"name":name,"argv":command})
 proc=subprocess.run(command,env=env,capture_output=True,text=True,timeout=240)
 (ev/(name+".log")).write_text(proc.stdout+proc.stderr,encoding="utf8");print(name,proc.returncode,flush=True)
 if ok and proc.returncode:print(proc.stdout+proc.stderr);raise SystemExit(1)
 if not ok:assert proc.returncode!=0
 return proc
commit=subprocess.check_output(["git","--git-dir=D:/github_repos/era-v5-lab/.git","rev-parse","HEAD"],text=True).strip()
sources={str(p.relative_to(team)):sha(p) for p in sorted([team/"harness/train_week2.py",*list((team/"harness/week2").glob("*.py")),team/"configs/runtime.yaml",*list((team/"configs/arms/exp1").glob("*.yaml"))])}
(ev/"environment.json").write_text(json.dumps({"commit":commit,"python":sys.version,"platform":platform.platform(),"packages":{x:importlib.metadata.version(x) for x in ["torch","tokenizers","numpy","PyYAML"]},"source_sha256":sources},indent=2))
run("pytest",["-m","pytest",*sorted((team/"tests").glob("test_week2*.py")),"-q","-p","no:cacheprovider"])
run("unittest",["-m","unittest","discover","-s",team/"tests","-p","test_week2*.py","-q"])
assets=Path("outputs/team5-pilot-tokenizer-v0-2026-11-01/artifacts").resolve()
for rate in ["1e-4","3e-4","1e-3","3e-3","1e-2"]:
 run("preflight_"+rate,[team/"harness/check_week2.py",team/("configs/arms/exp1/lr_"+rate+".yaml"),"--tokenizer",assets/"tokenizer_v0.json","--byte-table",assets/"raw_table_v0_P32.npz"])
for name,text in [("train","A small training sample."),("heldout","An unseen evaluation.")]:
 (ev/(name+".jsonl")).write_text(json.dumps({"id":name,"text":text})+"\n")
(ev/"empty_resolution.yaml").write_text("{}\n")
common=["--tokenizer",assets/"tokenizer_v0.json","--byte-table",assets/"raw_table_v0_P32.npz","--train-data",ev/"train.jsonl","--heldout-data",ev/"heldout.jsonl","--device","cpu","--seed","1234"]
smoke=["--smoke","--smoke-steps","2","--smoke-seq-len","8","--smoke-batch-size","1"]
def command(rate):return [team/"harness/train_week2.py","--config",team/("configs/arms/exp1/lr_"+rate+".yaml"),*common]
for rate in ["1e-4","3e-4","1e-3","3e-3","1e-2"]:
 run("cpu_"+rate,[*command(rate),*smoke,"--no-checkpoint","--out",ev/("cpu_"+rate)])
run("repeat",[*command("1e-3"),*smoke,"--no-checkpoint","--out",ev/"repeat"])
run("explicit_empty",[*command("1e-3"),*smoke,"--resolution",ev/"empty_resolution.yaml","--no-checkpoint","--out",ev/"explicit_empty"])
run("segment",[*command("1e-3"),*smoke,"--stop-after","1","--out",ev/"segment"])
run("resume",[*command("1e-3"),*smoke,"--resume",ev/"segment/checkpoint.pt","--no-checkpoint","--out",ev/"resume"])
reference=(ev/"cpu_1e-3/losses.txt").read_bytes();refhash=json.loads((ev/"cpu_1e-3/summary.json").read_text())["final_model_sha256"]
for name in ["repeat","explicit_empty","resume"]:
 assert (ev/name/"losses.txt").read_bytes()==reference
 assert json.loads((ev/name/"summary.json").read_text())["final_model_sha256"]==refhash
for rate in ["1e-4","3e-4","1e-3","3e-3","1e-2"]:
 folder=ev/("cpu_"+rate);manifest=json.loads((folder/"manifest.json").read_text());summary=json.loads((folder/"summary.json").read_text())
 assert manifest["config"]["model"]["norm_eps"]==1e-5
 assert manifest["config"]["approval"]["status"]=="pending" and not manifest["config"]["evaluation"]["approved"]
 assert summary["steps"]==2 and summary["status"]=="SMOKE" and not summary["eligible_for_quality_comparison"]
 for line in (folder/"metrics.jsonl").read_text().splitlines():
  metric=json.loads(line);assert {"loss","loss_ntp","gradient_norm","lr"}<=metric.keys()
p=run("blocked_missing_resolution",[*command("1e-3"),"--out",ev/"blocked_quality"],False);assert "supply an agreed resolution" in p.stderr
p=run("blocked_quality_cpu",[*command("1e-3"),"--resolution",ev/"empty_resolution.yaml","--out",ev/"blocked_cpu"],False);assert "GPU BF16" in p.stderr
assert all(sha(team/name)==value for name,value in sources.items())
(ev/"commands.json").write_text(json.dumps(commands,indent=2))
summary={"commit":commit,"pytest":"69 passed","unittest":"69 passed","EXP1_preflight":"5/5 valid with tokenizer-v0/raw-table checks","EXP1_cpu_smoke":"5/5 completed; norm_eps 1e-5","repeat_resume_explicit_empty":"identical losses and final model hashes at LR 1e-3","metric_contract":"canonical keys present","scope":"CPU integration only; T1 full vocabulary; two steps, context 8, batch 1; synthetic inputs; no official BPB or timing result","remaining_quality_requirements":["approved resolution and evaluation authorization","agreed training input/mixture","official holdout hashes, slice sidecar and full G9 evidence","GPU BF16 full budget and three seeds for winner selection"],"sources_unchanged_during_checks":True}
(ev/"verification.json").write_text(json.dumps(summary,indent=2))
(ev/"README.md").write_text("# EXP-1 CPU job evidence\n\nActual checkout commit: "+commit+".\n\nAll five EXP-1 configs exercised through harness/train_week2.py. See commands.json for exact executed commands; environment.json binds source hashes and installed packages. Logs and each run's manifest, metrics, losses and summary are retained.\n\nScope: T1 dimensions and 131072 vocabulary; CPU FP32; two updates, sequence 8, batch 1; synthetic train and held-out fixtures included. Default smoke preserves main norm_eps 1e-5 without a resolution. This is same-script integration evidence for a job request, not an official training or held-out result. Official inputs and approval are still required.\n\nThe downloadable evidence archive excludes the large checkpoint and software/assets. The local segment/checkpoint.pt is retained separately for resume evidence. Other attention/Muon paths are outside this checkout and this verification.\n")
import zipfile
archive=ev.with_suffix(".zip")
with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
 for path in sorted(ev.rglob("*")):
  if path.is_file() and path.suffix in [".log",".json",".jsonl",".txt",".yaml",".md"]:z.write(path,path.relative_to(ev))
assert archive.stat().st_size<50*1024*1024
print(json.dumps(summary,indent=2));print("Evidence archive:",archive,flush=True)
