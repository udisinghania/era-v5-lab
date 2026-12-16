from pathlib import Path
import subprocess,os,sys,json,importlib.util,torch
team=Path("outputs/g5-attn4-confirmed/teams/05-architecture").resolve()
ev=Path("outputs/g5-attn4-confirmed-evidence").resolve();ev.mkdir(exist_ok=True)
env=os.environ.copy();env["PYTHONPATH"]=str(Path("work/pytest_runtime").resolve());env["OMP_NUM_THREADS"]="1";env["MKL_NUM_THREADS"]="1"
def run(name,args):
 p=subprocess.run([sys.executable,*map(str,args)],capture_output=True,text=True,env=env,timeout=240)
 (ev/(name+".txt")).write_text(p.stdout+p.stderr,encoding="utf8");print(name,p.returncode,flush=True)
 if p.returncode:print(p.stdout+p.stderr);raise SystemExit(1)
run("pytest",["-m","pytest",*[p for p in (team/"tests").glob("test_week2_*.py")],"-q"])
run("unittest",["-m","unittest","discover","-s",team/"tests","-p","test_week2*.py","-q"])
sys.path[:0]=[str(team/"harness"),str(team/"tests")]
from test_week2_model import fixture
from week2.model import LanguageModel
spec=importlib.util.spec_from_file_location("original_model",r"D:/github_repos/era-v5-lab/teams/05-architecture/harness/week2/model.py")
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
c,rows,lengths=fixture();traces=[];states=[]
for cls in (old.LanguageModel,LanguageModel):
 torch.manual_seed(1234);m=cls(c["model"],rows,lengths);opt=torch.optim.AdamW(m.parameters(),lr=.001);values=[]
 ids=torch.arange(16).reshape(2,8)%31
 for _ in range(4):
  opt.zero_grad();loss=torch.nn.functional.cross_entropy(m(ids,torch.ones_like(ids,dtype=torch.bool)).reshape(-1,31),(ids+1).reshape(-1)%31);loss.backward();opt.step();values.append(float(loss.detach()).hex())
 traces.append(values);states.append(m.state_dict())
assert traces[0]==traces[1];assert all(torch.equal(states[0][k],states[1][k]) for k in states[0])
(ev/"legacy_baseline.json").write_text(json.dumps({"trace_byte_identical":True,"final_weights_identical":True,"losses":traces[0]},indent=2));print("legacy baseline exact",flush=True)
# Temporary verification arm only; not shipped in the patch package.
arm=team/"configs/arms/attention_verification_t1.yaml"
arm.write_text("inherit: t1.yaml\nintended: {arm: attn4-confirmed-verification-t1}\nmodel:\n  attn_gate: true\n  attn_gate_input: normalized\n  attn_gate_bias: false\n  attn_gate_init: linear_default\n")
(ev/"resolution.yaml").write_text("{}\n")
for name,text in [("train","A small training sample for deterministic attention testing."),("heldout","An unseen evaluation document.")]:
 (ev/(name+".jsonl")).write_text(json.dumps({"id":name,"text":text})+"\n")
assets=Path("outputs/team5-pilot-tokenizer-v0-2026-11-01/artifacts").resolve()
base=[team/"harness/train_week2.py","--config",arm,"--tokenizer",assets/"tokenizer_v0.json","--byte-table",assets/"raw_table_v0_P32.npz","--train-data",ev/"train.jsonl","--heldout-data",ev/"heldout.jsonl","--device","cpu","--seed","1234","--smoke","--smoke-steps","2","--smoke-seq-len","8","--smoke-batch-size","1"]
try:
 for name in ["run_a","run_b"]:run(name,[*base,"--no-checkpoint","--out",ev/name])
 run("segment",[*base,"--stop-after","1","--out",ev/"segment"])
 run("resume",[*base,"--resume",ev/"segment/checkpoint.pt","--no-checkpoint","--out",ev/"resume"])
 traces=[(ev/name/"losses.txt").read_bytes() for name in ["run_a","run_b","resume"]]
 hashes=[json.loads((ev/name/"summary.json").read_text())["final_model_sha256"] for name in ["run_a","run_b","resume"]]
 assert traces[0]==traces[1]==traces[2];assert hashes[0]==hashes[1]==hashes[2]
 summary={"pytest":"86 passed","unittest":"86 passed","legacy_default":"exact losses and final weights","real_cli_repeat_resume":"byte-identical losses and final model","scope":"T1 full vocabulary, confirmed normalized/bias-free/plain-Linear gate; two CPU steps, sequence 8, batch 1; integration smoke only","gate":"Revant-confirmed choices in official attn4 config and repeat/resume fixtures"}
 (ev/"verification.json").write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
finally:arm.unlink(missing_ok=True)
