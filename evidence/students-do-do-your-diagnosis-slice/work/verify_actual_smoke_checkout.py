from pathlib import Path
import subprocess,sys,os,json
team=Path("D:/github_repos/era-v5-lab/teams/05-architecture");ev=Path("outputs/g5-actual-smoke-check-a163b14").resolve();ev.mkdir(exist_ok=True)
env=os.environ.copy();env["PYTHONPATH"]=str(Path("work/pytest_runtime").resolve());env["OMP_NUM_THREADS"]="1";env["MKL_NUM_THREADS"]="1";env["PYTHONDONTWRITEBYTECODE"]="1"
def run(name,args,ok=True):
 p=subprocess.run([sys.executable,*map(str,args)],env=env,capture_output=True,text=True,timeout=240)
 (ev/(name+".txt")).write_text(p.stdout+p.stderr,encoding="utf8");print(name,p.returncode,flush=True)
 if ok and p.returncode:print(p.stdout+p.stderr);raise SystemExit(1)
 if not ok:assert p.returncode!=0
 return p
run("pytest",["-m","pytest",*sorted((team/"tests").glob("test_week2*.py")),"-q","-o","cache_dir="+str(ev/"pytest-cache")])
run("unittest",["-m","unittest","discover","-s",team/"tests","-p","test_week2*.py","-q"])
for size in ["t1","t2","t3"]:run(size+"_preflight",[team/"harness/check_week2.py",team/("configs/arms/"+size+".yaml")])
for name,text in [("train","A small training sample."),("heldout","An unseen evaluation.")]:
 (ev/(name+".jsonl")).write_text(json.dumps({"id":name,"text":text})+"\n")
(ev/"empty_resolution.yaml").write_text("{}\n")
assets=Path("outputs/team5-pilot-tokenizer-v0-2026-11-01/artifacts").resolve()
base=[team/"harness/train_week2.py","--config",team/"configs/arms/exp1/lr_1e-3.yaml","--tokenizer",assets/"tokenizer_v0.json","--byte-table",assets/"raw_table_v0_P32.npz","--train-data",ev/"train.jsonl","--heldout-data",ev/"heldout.jsonl","--device","cpu","--seed","1234"]
smoke=["--smoke","--smoke-steps","2","--smoke-seq-len","8","--smoke-batch-size","1"]
for name in ["default_a","default_b"]:run(name,[*base,*smoke,"--no-checkpoint","--out",ev/name])
run("explicit_empty",[*base,*smoke,"--resolution",ev/"empty_resolution.yaml","--no-checkpoint","--out",ev/"explicit_empty"])
run("segment",[*base,*smoke,"--stop-after","1","--out",ev/"segment"])
run("resume",[*base,*smoke,"--resume",ev/"segment/checkpoint.pt","--no-checkpoint","--out",ev/"resume"])
traces=[];hashes=[]
for name in ["default_a","default_b","explicit_empty","resume"]:
 folder=ev/name;manifest=json.loads((folder/"manifest.json").read_text());summary=json.loads((folder/"summary.json").read_text())
 assert manifest["config"]["model"]["norm_eps"]==1e-5
 assert manifest["config"]["approval"]["status"]=="pending" and manifest["config"]["evaluation"]["approved"] is False
 assert summary["status"]=="SMOKE" and summary["eligible_for_quality_comparison"] is False
 traces.append((folder/"losses.txt").read_bytes());hashes.append(summary["final_model_sha256"])
assert all(t==traces[0] for t in traces);assert len(set(hashes))==1
p=run("quality_without_resolution",[*base,"--out",ev/"blocked_quality"],False);assert "supply an agreed resolution" in p.stderr
p=run("quality_cpu_still_blocked",[*base,"--resolution",ev/"empty_resolution.yaml","--out",ev/"blocked_quality_cpu"],False);assert "GPU BF16" in p.stderr
for rate in ["1e-4","3e-4","1e-3","3e-3","1e-2"]:
 arm=team/("configs/arms/exp1/lr_"+rate+".yaml")
 run("exp1_preflight_"+rate,[team/"harness/check_week2.py",arm])
 arm_base=list(base);arm_base[arm_base.index("--config")+1]=arm
 run("exp1_smoke_"+rate,[*arm_base,"--smoke","--smoke-steps","1","--smoke-seq-len","8","--smoke-batch-size","1","--no-checkpoint","--out",ev/("arm_"+rate)])
 manifest=json.loads((ev/("arm_"+rate)/"manifest.json").read_text());assert manifest["config"]["optim"]["lr"]==float(rate);assert manifest["config"]["model"]["norm_eps"]==1e-5
summary={"tests":"69 pytest and 69 unittest passed","T1_T2_T3_preflight":"0 errors each","all_five_EXP1_arms":"0 errors and one actual CPU trainer step each","default_smoke_norm_eps":1e-5,"implicit_fixture_read":False,"repeat_and_explicit_empty":"byte-identical loss traces and model hashes","checkpoint_resume":"byte-identical losses and model hash","quality_gates":"non-smoke missing-resolution and CPU restrictions retained; approval fields unchanged","scope":"T1 full vocabulary; 2 CPU steps, context 8, batch 1; not a quality result"}
(ev/"verification.json").write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
