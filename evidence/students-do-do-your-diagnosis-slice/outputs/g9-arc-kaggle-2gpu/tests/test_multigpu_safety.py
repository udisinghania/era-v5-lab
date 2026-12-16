import importlib.util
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
