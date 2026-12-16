from pathlib import Path
import yaml
T=Path('outputs/g5-week2-harness/teams/05-architecture')
for name,ffn,steps in [('t1',512,245),('t2',768,1221),('t3',896,1221)]:
 obj={'inherit':f'../arms/{name}.yaml','intended':{'week2_harness':True,'official_step_time':False,'head_contract_status':'pending_g4_g5','profile':name.upper()},'model':{'expert_ffn_size':ffn,'activation':'swiglu','position':'rope','rope_theta':10000.0,'norm_eps':1e-6,'head_mode':'projected_ke2_tied','head_weight_chunk_size':512,'moe':{'bias_gamma':0.0,'dispatch':'loop'}},'run':{'steps':steps,'micro_batch_size':1,'eval_every_steps':50,'dtype':'bf16'},'optim':{'name':'adamw','lr':None,'weight_decay':0.0,'betas':[0.9,0.999],'eps':1e-8,'schedule':'constant'},'evaluation':{'boundary_policy':'bos_per_document_then_previous_token_context_at_chunk_boundary','approval_status':'pending_data_owner','score_all_text_tokens':True,'structural_token_loss':False}}
 raw=yaml.safe_dump(obj,sort_keys=False)
 lines=[]
 for line in raw.splitlines():
  if ':' in line:line+='  # source: G5 lead plan 5730f97 for sizes/budgets; new implementation choices provisional, see docs/HARNESS_WEEK2.md'
  lines.append(line)
 (T/f'configs/week2/{name}.yaml').write_text('\n'.join(lines)+'\n',encoding='utf8')
(T/'harness/week2/model.py').write_text((T/'harness/week2/model.py').read_text().replace('self.embedding.vocabulary_weight()','self.embedding.vocabulary_weight(self.spec.get("head_weight_chunk_size",512))'),encoding='utf8')
(T/'harness/train_week2.py').write_text('''"""Week-2 reference harness; run --help. Accepted train.py is unchanged."""
from __future__ import annotations
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse
from contextlib import nullcontext
import importlib
import json
import math
from pathlib import Path
import random
import time
import numpy as np
import torch
from week2.artifacts import Artifacts,sha256
from week2.config import load,validate
from week2.data import DocumentWindows,BatchStream
from week2.model import LanguageModel
from week2.evaluation import evaluate,token_nll

class JsonWriter:
    def __init__(self,out):self.file=(out/"metrics.jsonl").open("w",encoding="utf8")
    def write(self,row):
        self.file.write(json.dumps(row,allow_nan=False)+"\\n")
        if row.get("step",0)%10==0:self.flush()
    def flush(self):self.file.flush()
    def close(self):self.file.close()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--tokenizer",type=Path,required=True)
    p.add_argument("--byte-table",type=Path,required=True)
    p.add_argument("--train-data",type=Path,required=True)
    p.add_argument("--heldout-data",type=Path,required=True)
    p.add_argument("--heldout-report",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--lr",type=float,required=True)
    p.add_argument("--seed",type=int,default=1234)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--smoke",action="store_true",help="Marks output NOT a quality result; required for CPU or provisional contracts")
    p.add_argument("--smoke-steps",type=int,default=3)
    p.add_argument("--smoke-seq-len",type=int)
    p.add_argument("--smoke-batch-size",type=int)
    p.add_argument("--head-mode",choices=["projected_ke2_tied","untied_dense"])
    p.add_argument("--contracts-approved",action="store_true",help="Use only after lead/G4 approve tying and evaluator policy; approval reference also required")
    p.add_argument("--approval-reference")
    p.add_argument("--logger-factory",help="G8 adapter module:function returning writer(out_dir) with write/flush/close")
    p.add_argument("--stop-after",type=int)
    args=p.parse_args()
    if args.out.exists() and any(args.out.iterdir()):p.error("Use a fresh output directory")
    if not args.smoke and (args.device!="cuda" or not args.contracts_approved or not args.approval_reference or not args.heldout_report):
        p.error("Quality run requires CUDA, actual contract approval reference and heldout zero-match report")
    if not args.smoke and (args.smoke_seq_len or args.smoke_batch_size):p.error("Smoke shape overrides forbidden in quality runs")
    cfg=load(args.config);cfg["optim"]["lr"]=args.lr;cfg["run"]["seed"]=args.seed
    if args.head_mode:cfg["model"]["head_mode"]=args.head_mode
    if args.smoke:
        cfg["run"]["steps"]=args.smoke_steps;cfg["run"]["dtype"]="fp32" if args.device=="cpu" else cfg["run"]["dtype"]
        if args.smoke_seq_len:cfg["model"]["block_size"]=args.smoke_seq_len
        if args.smoke_batch_size:cfg["run"]["batch_size"]=args.smoke_batch_size;cfg["run"]["micro_batch_size"]=args.smoke_batch_size
    errors=validate(cfg)
    if errors:p.error("; ".join(errors))
    if args.smoke_steps<=0 or (args.stop_after is not None and args.stop_after<=0):p.error("Step counts must be positive")
    device=torch.device(args.device)
    if device.type=="cuda" and cfg["run"]["dtype"]=="bf16" and not torch.cuda.is_bf16_supported():p.error("GPU lacks native BF16 support; request appropriate hardware, no silent FP16 substitution")
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    artifacts=Artifacts(args.tokenizer,args.byte_table)
    train_hash=sha256(args.train_data);heldout_hash=sha256(args.heldout_data)
    if train_hash==heldout_hash:p.error("Training and holdout files are identical")
    if args.heldout_report:
        report=json.loads(args.heldout_report.read_text(encoding="utf8"))
        if report.get("heldout_sha256")!=heldout_hash or report.get("matches")!=0 or not report.get("fingerprint_set_id"):
            p.error("Heldout report must bind this file to zero matches and fingerprint identity")
    args.out.mkdir(parents=True,exist_ok=True)
    train=DocumentWindows(args.train_data,artifacts,cfg["model"]["block_size"])
    val=DocumentWindows(args.heldout_data,artifacts,cfg["model"]["block_size"])
    stream=BatchStream(train,cfg["run"]["batch_size"],args.seed)
    model=LanguageModel(cfg["model"],artifacts.bytes,artifacts.lengths).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,betas=tuple(cfg["optim"]["betas"]),eps=cfg["optim"]["eps"],weight_decay=cfg["optim"]["weight_decay"])
    def amp():return torch.autocast(device_type="cuda",dtype=torch.bfloat16) if device.type=="cuda" and cfg["run"]["dtype"]=="bf16" else nullcontext()
    external=None
    if args.logger_factory:
        module,name=args.logger_factory.split(":",1);external=getattr(importlib.import_module(module),name)(args.out)
    writer=JsonWriter(args.out)
    manifest={"baseline_commit":"5730f97","resolved_config":cfg,"artifacts":artifacts.identity(),"train_sha256":train_hash,"heldout_sha256":heldout_hash,"heldout_report_sha256":sha256(args.heldout_report) if args.heldout_report else None,"parameters":model.parameter_count(),"torch":torch.__version__,"device":str(device),"gpu":torch.cuda.get_device_name() if device.type=="cuda" else None,"status":"SMOKE_NOT_A_QUALITY_RESULT" if args.smoke else "CONTRACT_APPROVED_RUN","approval_reference":args.approval_reference,"g8_external_writer":bool(external),"checkpoint_resume":"not implemented in this focused Week2 runner"}
    (args.out/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
    trace=[];started=time.perf_counter()
    def log(row):
        writer.write(row)
        if external:external.write(row)
    try:
        log(dict(step=0,**evaluate(model,val,1,device,amp)))
        steps=cfg["run"]["steps"]
        if args.stop_after is not None:steps=min(steps,args.stop_after)
        for step in range(1,steps+1):
            if device.type=="cuda":torch.cuda.synchronize()
            tick=time.perf_counter();x,y,byte_lengths=stream.next(device)
            optimizer.zero_grad(set_to_none=True);count=int((y!=-100).sum());total=0.0
            micro=cfg["run"]["micro_batch_size"]
            for start in range(0,len(x),micro):
                tx,ty=x[start:start+micro],y[start:start+micro]
                with amp():nll=token_nll(model(tx,ty!=-100),ty);loss=nll.sum()/count
                if not torch.isfinite(loss):raise ValueError("Nonfinite training loss")
                loss.backward();total+=float(loss.detach())
            for name,param in model.named_parameters():
                if param.grad is not None and not torch.isfinite(param.grad).all():raise ValueError("Nonfinite gradient: "+name)
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg["run"]["grad_clip"],error_if_nonfinite=True)
            optimizer.step()
            if any(not torch.isfinite(v).all() for v in model.parameters()):raise ValueError("Nonfinite parameter")
            if device.type=="cuda":torch.cuda.synchronize()
            ms=(time.perf_counter()-tick)*1000;trace.append(total)
            row={"step":step,"train/ce_loss":total,"loss_total":total,"loss_ntp":total,"loss":total,"lr":args.lr,"gradient_norm":float(norm),"gradient_clipping_applied":float(norm)>cfg["run"]["grad_clip"],"train/scored_tokens":count,"train/input_positions":x.numel(),"train/utf8_bytes":int(byte_lengths.sum()),"perf/step_ms":ms,"tokens_per_second":x.numel()/(ms/1000),"gpu_alloc_gb":torch.cuda.memory_allocated()/1024**3 if device.type=="cuda" else 0.0}
            if step%cfg["run"]["eval_every_steps"]==0 or step==steps:row.update(evaluate(model,val,1,device,amp))
            log(row)
        writer.flush()
        if external:external.flush()
        torch.save({"model":model.state_dict(),"optimizer":optimizer.state_dict(),"stream":stream.state_dict(),"torch_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,"python_rng":random.getstate(),"numpy_rng":np.random.get_state(),"config":cfg,"step":steps,"manifest":manifest},args.out/"checkpoint.pt")
        (args.out/"losses.txt").write_text("\\n".join(float(v).hex() for v in trace)+"\\n",encoding="utf8")
        (args.out/"summary.json").write_text(json.dumps({"status":"SMOKE" if args.smoke else ("COMPLETED" if steps==cfg["run"]["steps"] else "STOPPED_NOT_FINAL"),"steps":steps,"wall_seconds":time.perf_counter()-started,"first_ce":trace[0],"last_ce":trace[-1],"quality_claim":False if args.smoke or steps<cfg["run"]["steps"] else True},indent=2),encoding="utf8")
    finally:
        writer.close()
        if external:external.close()

if __name__=="__main__":main()
''',encoding='utf8')
print('Added T1/T2/T3 configs and runner')
