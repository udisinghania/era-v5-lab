"""Reproduce planning counts using the lab's unchanged sizing formula."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

sys.stdout.reconfigure(encoding="utf-8")
source = Path(r"D:\github_repos\era-v5-lab\teams\05-architecture\harness\sizing.py")
module = importlib.util.spec_from_file_location("lab_sizing", source)
sizing = importlib.util.module_from_spec(module)
module.loader.exec_module(sizing)
stages = [
    ("D", 8, 1, 1, 1536, 52628257, 52628257),
    ("M", 8, 8, 2, 192, 52671265, 31437601),
    ("MD", 9, 8, 2, 192, 57790753, 33902881),
    ("ME", 8, 16, 2, 192, 81031969, 31486753),
    ("MDE", 9, 16, 2, 192, 89696545, 33958177),
]
report = {
    "status": "formula counts only; actual model construction not yet checked",
    "formula_path": str(source),
    "formula_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    "stages": [],
}
for name, layers, experts, top_k, hidden, expected_total, expected_active in stages:
    spec = sizing.spec(768, layers, 12, 4, hidden, num_experts=experts,
                       num_shared=0, top_k=top_k, head="kas_v2", mtp=False)
    result = sizing.count(spec)
    assert (result["total"], result["active"]) == (expected_total, expected_active)
    assert 49_000_000 <= result["total"] <= 100_000_000
    report["stages"].append({"id": name, "spec": spec, **result})
destination = Path(__file__).resolve().parents[1] / "outputs/growth-stage-counts.json"
destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print("PASS: all five plan counts match the lab formula and the 49M–100M total-parameter range.")
print("Parameter formula SHA256:", report["formula_sha256"])
print("Complete matrix floor: 9 runs/seed x 2 seeds x 100M = 1.8B tokens.")
