import copy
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
