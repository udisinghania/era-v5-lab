"""Offline routing census on the first training batch; not inside timed runs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--harness", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.harness.resolve()))
    from week2.artifacts import Artifacts
    from week2.data import BatchStream, DocumentWindows
    from week2.model import LanguageModel
    torch.set_num_threads(1)
    torch.manual_seed(1234)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    manifest = json.loads((args.experiment / "dense-0/manifest.json").read_text(encoding="utf8"))
    command = json.loads((args.experiment / "dense-0.command.json").read_text(encoding="utf8"))
    get = lambda name: Path(command[command.index("--" + name) + 1])
    artifacts = Artifacts(get("tokenizer"), get("byte-table"))
    cfg = manifest["config"]
    dataset = DocumentWindows(get("train-data"), artifacts, cfg["model"]["block_size"])
    stream = BatchStream(dataset, cfg["run"]["batch_size"], 1234)
    model = LanguageModel(cfg["model"], artifacts.bytes, artifacts.lengths).cuda()
    records = []

    def hook(index):
        def collect(module, values):
            x, valid = values
            with torch.autocast("cuda", enabled=False):
                choice = torch.nn.functional.linear(x.reshape(-1, x.shape[-1]).float(), module.router.weight.float()).softmax(-1).topk(module.topk, dim=-1).indices
            counts = torch.bincount(choice[valid.flatten()].flatten(), minlength=len(module.experts)).cpu().tolist()
            bins = {((count + 63) // 64) * 64 for count in counts if count}
            records.append({"layer": index, "expert_counts": counts, "load_bins": len(bins),
                "live_routes": sum(counts), "largest_load_padded_slots": max(counts) * len(counts),
                "bucketed_slots": sum(((count + 63) // 64) * 64 for count in counts)})
        return collect

    for i, block in enumerate(model.blocks):
        block.moe.register_forward_pre_hook(hook(i))
    digest = hashlib.sha256()
    planned_batches = []
    for step in range(cfg["run"]["steps"]):
        x, y, lengths = stream.next(torch.device("cpu"))
        for tensor in (x, y, lengths):
            digest.update(tensor.numpy().tobytes())
        planned_batches.append({"step": step + 1, "scored_tokens": int((y != -100).sum()), "utf8_bytes": int(lengths.sum())})
        if step == 0:
            first_x, first_y = x, y
    x, y = first_x.cuda(), first_y.cuda()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(x), cfg["run"]["micro_batch_size"]):
            end = start + cfg["run"]["micro_batch_size"]
            model.hidden(x[start:end], y[start:end] != -100)
    result = {"scope": "INITIAL_FIRST_BATCH_ONLY_NOT_FINAL_ROUTING", "moe_calls_per_step": len(records),
        "expert_gemm_groups_per_step": sum(r["load_bins"] for r in records), "records": records,
        "common_planned_batches_sha256": digest.hexdigest(), "planned_batches": planned_batches}
    (args.experiment / "initial_route_profile.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print("First-batch MoE calls:", len(records), "load bins:", result["expert_gemm_groups_per_step"], flush=True)


if __name__ == "__main__":
    main()
