"""Objective/gradient semantics, configuration rejection and metric integration."""
import sys
import unittest
import tempfile
import json
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))
from train import training_loss, mtp_weight_for, run, as_map
from check_config import load_settings, merge, errors_for

class LossObjectiveTests(unittest.TestCase):
    def test_zero_weight_excludes_mtp_gradient(self):
        n = torch.tensor(2.0, requires_grad=True)
        m = torch.tensor(3.0, requires_grad=True)
        total = training_loss(n, m, 0.0)
        total.backward()
        self.assertEqual(total.item(), 2.0)
        self.assertEqual(n.grad.item(), 1.0)
        self.assertIsNone(m.grad)

    def test_one_weight_matches_legacy_value_and_gradients(self):
        n = torch.tensor(2.0, requires_grad=True)
        m = torch.tensor(3.0, requires_grad=True)
        total = training_loss(n, m, 1.0)
        self.assertTrue(torch.equal(total, n + m))
        total.backward()
        self.assertEqual((n.grad.item(), m.grad.item()), (1.0, 1.0))

    def test_fractional_weight_scales_gradient(self):
        n = torch.tensor(2.0, requires_grad=True)
        m = torch.tensor(3.0, requires_grad=True)
        total = training_loss(n, m, 0.25)
        total.backward()
        self.assertEqual(total.item(), 2.75)
        self.assertEqual(m.grad.item(), 0.25)

    def test_legacy_config_default(self):
        self.assertEqual(mtp_weight_for({}), 1.0)

    def test_invalid_weights_rejected_by_runtime_and_checker(self):
        for value in [-1.0, float("nan"), float("inf"), True, "1", None]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    mtp_weight_for({"loss.mtp_weight": value})
                self.assertTrue(errors_for([{"key": "loss.mtp_weight", "value": value, "source": "test"}]))

    def test_metric_objective_and_legacy_alias(self):
        cfg = as_map(merge(load_settings(ROOT / "configs/config_v0.yaml"), ROOT / "configs/small/tiny_moe.yaml"))
        cfg["tiny.steps"] = 3
        cfg["loss.mtp_weight"] = 0.25
        with tempfile.TemporaryDirectory() as tmp:
            run(cfg, Path(tmp), torch.device("cpu"))
            rows = [json.loads(line) for line in (Path(tmp) / "metrics.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertEqual(row["loss"], row["loss_ntp"])
            self.assertEqual(row["mtp_weight"], 0.25)
            self.assertAlmostEqual(row["loss_total"], row["loss_ntp"] + 0.25 * row["loss_mtp"], places=5)

if __name__ == "__main__":
    unittest.main()
