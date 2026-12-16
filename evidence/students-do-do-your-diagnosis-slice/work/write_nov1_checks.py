from pathlib import Path
T=Path('outputs/g5-nov1-deliverables/teams/05-architecture')
(T/'harness/validate_experiment_pack.py').write_text('''"""Validate planning specifications, NOT training capability or official config_v1."""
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
    return merge(merge(common, profile), arm["overrides"])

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
''',encoding='utf8')
(T/'tests/test_nov1_pack.py').write_text('''import copy
import json
from pathlib import Path
import sys
import unittest
import yaml
TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "harness"))
from validate_experiment_pack import validate, resolve, invariant_errors

class PlanningPackTests(unittest.TestCase):
    def setUp(self):
        self.manifest=json.loads((TEAM/"configs/week2/manifest.json").read_text())
    def resolved(self, id):
        entry=next(x for x in self.manifest["arms"] if x["id"]==id)
        arm=yaml.safe_load((TEAM/entry["file"]).read_text())
        return resolve(TEAM,self.manifest,arm)
    def test_pack_valid_and_honestly_pending(self):
        report=validate(TEAM)
        self.assertEqual(report["specification_errors"],[])
        self.assertEqual(len(report["pending_nonexecutable_arms"]),13)
    def test_instructor_sizes(self):
        for name,w,l,h,kv,e,f,s in [("t1",256,6,4,2,8,512,1024),("t2",512,8,8,2,16,768,2048),("t3",640,10,10,2,16,896,2048)]:
            c=yaml.safe_load((TEAM/f"configs/week2/profiles/{name}.yaml").read_text())
            self.assertEqual((c["model"]["d_model"],c["model"]["n_layers"],c["attention"]["n_heads"],c["attention"]["n_kv_heads"],c["moe"]["num_routed_experts"],c["moe"]["expert_ffn_size"],c["data"]["seq_len"]),(w,l,h,kv,e,f,s))
    def test_lr_log_spacing(self):
        import math
        vals=[self.resolved(f"EXP1-LR{i}")["optimizer"]["peak_lr"] for i in range(1,6)]
        for x,y in zip(vals,vals[1:]):self.assertAlmostEqual(math.log10(y)-math.log10(x),0.25)
    def test_expert_single_variable_changes(self):
        base=self.resolved("T2-BASE")
        for arm,key in [("EXP3-E8","num_routed_experts"),("EXP3-NOSHARED","num_shared_experts")]:
            c=self.resolved(arm);c["moe"][key]=base["moe"][key]
            self.assertEqual(c,base)
    def test_bad_geometry_rejected(self):
        c=self.resolved("T2-BASE");c["attention"]["n_heads"]=7
        self.assertTrue(invariant_errors(c))
    def test_bad_token_budget_rejected(self):
        c=self.resolved("T2-BASE");c["budget"]["training_input_tokens"]+=1
        self.assertIn("token budget mismatch",invariant_errors(c))
    def test_exp5_unresolved_not_fabricated(self):
        c=self.resolved("EXP5-KE2")
        self.assertIsNone(c["head"]["ke2_head_contract"])
        self.assertFalse(c["contracts"]["head_tying_approved"])
        self.assertFalse(c["meta"]["runnable"])

if __name__ == "__main__": unittest.main()
''',encoding='utf8')
print('Created planning validator and 7 tests')
