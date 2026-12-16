"""Validate planning specifications, NOT training capability or official config_v1."""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import sys
import yaml

def merge(base, override):
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out

def resolve(team, manifest, arm):
    common = yaml.safe_load((team / manifest["common"]).read_text(encoding="utf8"))
    profile = yaml.safe_load((team / manifest["profiles"][arm["profile"]]).read_text(encoding="utf8"))
    cfg = merge(merge(common, profile), arm["overrides"])
    cfg["run"]["max_wall_hours"] = arm["max_wall_hours_per_seed"]
    cfg["run"]["max_devices"] = arm["max_devices"]
    return cfg

def invariant_errors(cfg):
    errors = []
    m, a, e, b = (cfg[k] for k in ["model", "attention", "moe", "budget"])
    if m["d_model"] != a["n_heads"] * a["qk_head_dim"]:
        errors.append("query geometry mismatch")
    if a["n_heads"] % a["n_kv_heads"]:
        errors.append("GQA head ratio mismatch")
    if a["qk_head_dim"] % 2:
        errors.append("RoPE head dimension must be even")
    if not 1 <= e["top_k"] <= e["num_routed_experts"]:
        errors.append("invalid top-k")
    if e["expert_ffn_size"] <= 0 or e["num_shared_experts"] < 0:
        errors.append("invalid expert dimensions")
    denominator = b["micro_batch_size"] * cfg["data"]["seq_len"] * b["world_size"]
    if b["global_input_tokens_per_step"] % denominator:
        errors.append("noninteger accumulation")
    if b["training_input_tokens"] != b["global_input_tokens_per_step"] * b["step_count"]:
        errors.append("token budget mismatch")
    if cfg["tokenizer"]["vocab_size"] != 131072:
        errors.append("Week-2 vocabulary mismatch")
    if cfg["embedding"]["raw_codec_dim"] != 256 * cfg["embedding"]["pos_dim"]:
        errors.append("G4 raw codec shape mismatch")
    return errors

def validate(team):
    manifest = json.loads((team / "configs/week2/manifest.json").read_text())
    errors, pending, hashes = [], [], {}
    seen = set()
    for entry in manifest["arms"]:
        if entry["id"] in seen:
            errors.append("duplicate arm ID")
        seen.add(entry["id"])
        arm = yaml.safe_load((team / entry["file"]).read_text(encoding="utf8"))
        cfg = resolve(team, manifest, arm)
        errors.extend(entry["id"] + ": " + s for s in invariant_errors(cfg))
        if not arm["seeds"] or len(set(arm["seeds"])) != len(arm["seeds"]):
            errors.append(entry["id"] + ": invalid seeds")
        if arm["max_wall_hours_per_seed"] <= 0:
            errors.append(entry["id"] + ": invalid time cap")
        if cfg["meta"]["runnable"]:
            errors.append(entry["id"] + ": draft must not claim runnable")
        pending.append(entry["id"])
        hashes[entry["id"]] = hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    for path in (team / "configs/week2").rglob("*.yaml"):
        for n, line in enumerate(path.read_text(encoding="utf8").splitlines(),1):
            if line.strip() and not line.lstrip().startswith("#") and "# source:" not in line:
                errors.append(str(path) + ":" + str(n) + ": missing source")
    return {"specification_errors": errors, "pending_nonexecutable_arms": pending,
            "resolved_draft_config_hashes": hashes,
            "scope": "Planning structure only; no training, G6 runtime, approvals or scientific results verified"}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--team-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--require-runnable", action="store_true")
    args = parser.parse_args()
    report = validate(args.team_dir)
    print(json.dumps(report, indent=2))
    print(str(len(report["specification_errors"])) + " specification errors")
    if args.require_runnable:
        print("BLOCKED: shared contracts/harness not ready; this is not a training release")
    return int(bool(report["specification_errors"]) or args.require_runnable)

if __name__ == "__main__":
    sys.exit(main())
