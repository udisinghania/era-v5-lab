from pathlib import Path
import shutil
root=Path('outputs/g9-arc-kaggle-2gpu');shutil.copytree('outputs/g9-arc-kaggle',root,dirs_exist_ok=True)
h=root/'teams/09-evaluation/harness_code_indic'
(h/'run_arc_2gpu.py').write_text('''"""Optional two-GPU ARC repeat. Original G9 source files remain unchanged.

accelerate launch --multi_gpu --num_processes 2 --mixed_precision no run_arc_2gpu.py
Uses lm-eval's own data sharding and global metric aggregation, not averaged scores.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from datetime import datetime, timezone
from importlib import metadata

HERE=Path(__file__).resolve().parent
REVISION="e5dfabbcffd9b0c7b31d89b82c5a6b72e663f32c"


def validate_result(result):
    if not isinstance(result,dict):raise ValueError("Rank zero received no aggregate result")
    if result.get("n-shot",{}).get("arc_challenge")!=25:raise ValueError("Expected 25-shot result")
    counts=result.get("n-samples",{}).get("arc_challenge",{})
    if counts.get("original")!=1172 or counts.get("effective")!=1172:
        raise ValueError("Expected exactly the full 1172-item result, not a per-rank subset")
    scores=result.get("results",{}).get("arc_challenge",{})
    for key in ["acc_norm,none","acc_norm_stderr,none"]:
        if key not in scores or not isinstance(scores[key],(int,float)) or not math.isfinite(scores[key]):
            raise ValueError("Missing/nonfinite metric: "+key)
    if not 0<=scores["acc_norm,none"]<=1:raise ValueError("Accuracy must be a fraction")
    if scores["acc_norm_stderr,none"]<0:raise ValueError("Invalid standard error")


def write_rank_zero(rank,out_dir,record):
    if rank!=0:return False
    validate_result(record)
    path=Path(out_dir)/"results.json"
    if path.exists():raise FileExistsError("Use a fresh tag; never overwrite a completed result")
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(record,indent=1,ensure_ascii=False,default=str,allow_nan=False)+"\\n",encoding="utf8")
    return True


def local_source_hashes():
    names=["run_lm_eval.py","run_arc_2gpu.py","fetch_weights.py","published_scores.json"]
    return {name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in names}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag",default="rotation_udit_qwen25_arc_challenge_2gpu")
    p.add_argument("--check-only",action="store_true",help="Two-GPU communication/I/O check; no model or benchmark evaluation")
    args=p.parse_args()
    if Path(args.tag).name!=args.tag or args.tag in [".",".."]:p.error("Tag must be a plain directory name")
    if int(os.environ.get("WORLD_SIZE","1"))!=2:p.error("Launch with accelerate --multi_gpu --num_processes 2")
    import torch
    from accelerate import Accelerator
    if torch.cuda.device_count()!=2:p.error("This extension expects exactly two visible CUDA GPUs")
    local_rank=int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    accelerator=Accelerator()
    if accelerator.num_processes!=2 or accelerator.device.type!="cuda":raise RuntimeError("Two-rank CUDA launch failed")
    rank=accelerator.process_index
    out_dir=HERE/"runs/qwen2.5-1.5b"/args.tag
    # Each process inspects identical immutable config/weights before evaluation.
    spec=json.loads((HERE/"published_scores.json").read_text(encoding="utf8"))["models"]["qwen2.5-1.5b"]
    if spec["revision"]!=REVISION or spec["max_length"]!=4096:raise ValueError("Pinned Qwen identity/context changed")
    if metadata.version("lm_eval")!="0.4.13":raise ValueError("Use the approved lm-eval 0.4.13; no silent version substitution")
    from fetch_weights import local_dir
    weights=local_dir(spec["hf_id"],REVISION)
    provenance=weights/"SOURCE.json"
    if not provenance.is_file():raise ValueError("Fetch approved weights once BEFORE launching workers")
    identity=json.loads(provenance.read_text())
    if identity.get("revision")!=REVISION or identity.get("hf_id")!=spec["hf_id"]:raise ValueError("Weights identity mismatch")
    if (out_dir/"results.json").exists():raise FileExistsError("Existing result: choose a fresh tag")
    import torch.distributed as dist
    observation={"rank":rank,"local_rank":local_rank,"device":str(accelerator.device),"gpu":torch.cuda.get_device_name(local_rank),"source_hashes":local_source_hashes()}
    ranks=[None,None];dist.all_gather_object(ranks,observation)
    if len({x["local_rank"] for x in ranks})!=2:raise RuntimeError("Workers are not on distinct GPUs")
    if ranks[0]["source_hashes"]!=ranks[1]["source_hashes"]:raise RuntimeError("Worker source mismatch")
    print(f"Rank {rank}: ready on {observation['device']} ({observation['gpu']})",flush=True)
    if accelerator.is_main_process:
        out_dir.mkdir(parents=True,exist_ok=True)
        (out_dir/"distributed_preflight.json").write_text(json.dumps({"world_size":2,"workers":ranks,"check_only":args.check_only},indent=2),encoding="utf8")
    accelerator.wait_for_everyone()
    if args.check_only:
        number=torch.tensor([rank+1],device=accelerator.device)
        dist.all_reduce(number)
        if int(number.item())!=3:raise RuntimeError("GPU all-reduce check failed")
        print(f"Rank {rank}: communication PASS",flush=True)
        accelerator.wait_for_everyone()
        return
    import run_lm_eval as official
    official.keep_only_scored_logits()
    official.use_memory_efficient_sdpa()
    official.apply_generation_cap()
    from lm_eval.models.huggingface import HFLM
    from lm_eval.tasks import TaskManager
    import lm_eval
    model_args=f"pretrained={weights.as_posix()},dtype=bfloat16,max_length=4096"
    started=time.time()
    # Instantiate HFLM directly so rank/device assignment can be checked before
    # evaluation. It creates its own Accelerate state and lets lm-eval shard docs.
    lm=HFLM(pretrained=str(weights),dtype="bfloat16",max_length=4096,batch_size=1)
    if lm.rank!=rank or lm.world_size!=2:raise RuntimeError("HFLM did not enable data-parallel sharding")
    if torch.device(lm.device).index!=local_rank:raise RuntimeError("HFLM on incorrect device")
    result=lm_eval.simple_evaluate(model=lm,tasks=["arc_challenge"],num_fewshot=25,batch_size=1,
        use_cache=str(out_dir/"lm_cache"),limit=None,log_samples=False,
        task_manager=TaskManager(include_path=str(HERE/"tasks")),apply_chat_template=False,fewshot_as_multiturn=False)
    elapsed=time.time()-started
    # Only rank 0 receives the globally aggregated metrics. Never merge/average
    # rank-local standard errors or report 586 examples as the full benchmark.
    if accelerator.is_main_process:
        validate_result(result)
        record={"model":"qwen2.5-1.5b","hf_id":spec["hf_id"],"revision":REVISION,
            "model_args":model_args,"tag":args.tag,"tasks":["arc_challenge"],"limit":None,
            "samples_file":None,"batch_size":"1","log_samples":False,
            "execution":"accelerate_data_parallel_two_gpus","world_size":2,"workers":ranks,
            "wrapper":"run_arc_2gpu.py","wrapper_sha256":local_source_hashes()["run_arc_2gpu.py"],
            "scored_logits_only":True,"sdpa_gqa":"repeat_kv + memory-efficient kernel",
            "generation_cap":official.GENERATION_CAP_LOG or ["no generation_config override present"],
            "started_utc":datetime.fromtimestamp(started,timezone.utc).isoformat(),"wall_seconds":elapsed,
            "env":{"python":sys.version,**{k:metadata.version(k) for k in ["torch","transformers","accelerate","datasets","lm_eval"]}},
            **{k:result.get(k) for k in ["results","versions","n-shot","n-samples","higher_is_better"]}}
        write_rank_zero(rank,out_dir,record)
        print(json.dumps({"result_path":str(out_dir/"results.json"),"score":record["results"]["arc_challenge"]},indent=2),flush=True)
    elif result is not None:raise RuntimeError("Unexpected non-main aggregate result")
    accelerator.wait_for_everyone()

if __name__=="__main__":main()
''',encoding='utf8')
(root/'tests').mkdir(exist_ok=True)
(root/'tests/test_multigpu_safety.py').write_text('''import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("multi",ROOT/"teams/09-evaluation/harness_code_indic/run_arc_2gpu.py")
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def fixture():return {"n-shot":{"arc_challenge":25},"n-samples":{"arc_challenge":{"original":1172,"effective":1172}},"results":{"arc_challenge":{"acc_norm,none":0.54,"acc_norm_stderr,none":0.01}}}

class SafetyTests(unittest.TestCase):
    def test_full_aggregate_accepted(self):m.validate_result(fixture())
    def test_half_dataset_rejected(self):
        r=fixture();r["n-samples"]["arc_challenge"]["effective"]=586
        with self.assertRaises(ValueError):m.validate_result(r)
    def test_wrong_shots_rejected(self):
        r=fixture();r["n-shot"]["arc_challenge"]=0
        with self.assertRaises(ValueError):m.validate_result(r)
    def test_nonfinite_rejected(self):
        r=fixture();r["results"]["arc_challenge"]["acc_norm,none"]=float("nan")
        with self.assertRaises(ValueError):m.validate_result(r)
    def test_nonmain_does_not_write(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(m.write_rank_zero(1,d,None));self.assertEqual(list(Path(d).iterdir()),[])
    def test_main_writes_unmodified_global_metrics(self):
        with tempfile.TemporaryDirectory() as d:
            r=fixture();self.assertTrue(m.write_rank_zero(0,d,r));self.assertEqual(json.loads((Path(d)/"results.json").read_text()),r)
    def test_completed_result_never_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            m.write_rank_zero(0,d,fixture())
            with self.assertRaises(FileExistsError):m.write_rank_zero(0,d,fixture())
    def test_no_result_rejected(self):
        with self.assertRaises(ValueError):m.validate_result(None)

if __name__=="__main__":unittest.main()
''',encoding='utf8')
print(root.resolve())
