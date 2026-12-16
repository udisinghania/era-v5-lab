"""Local fixture entrypoint; calls the combined checkout's actual G5 trainer.

Only fixture config/artifacts and explicit smoke scope are substituted. Launcher
owned device, interval, watchdog, run ID, output and start mode are retained.
"""
import copy
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

repo = Path(os.environ["COMBINED_REPO_WINDOWS"])
g5 = repo / "teams/05-architecture"
sys.path[:0] = [str(g5 / "harness"), str(g5 / "tests"),
               str(repo / "teams/07-infrastructure"),
               str(repo / "teams/08-monitoring/metrics_logger")]
import train_week2
from test_week2_model import fixture

cfg, rows, _ = fixture()
cfg["model"]["ke_max_pos"] = rows.shape[1]
cfg["run"].update(dtype="bf16", batch_size=1, micro_batch_size=1)
artifacts = SimpleNamespace(
    bytes=rows, lengths=np.ones(len(rows), dtype=np.int16),
    pos_dim=rows.shape[1], bos_id=0, pad_id=1, normalize_input=False,
    encode=lambda text: [ord(char) - ord("a") + 2 for char in text],
    identity=lambda: {"fixture": "local-launcher-integration"},
)
sys.argv.extend(["--smoke", "--smoke-steps", "3", "--smoke-batch-size", "1"])
out = Path(sys.argv[sys.argv.index("--out") + 1])
out.parent.mkdir(parents=True, exist_ok=True)
(out.parent / "actual-trainer-argv.json").write_text(json.dumps(sys.argv))
with patch.object(train_week2, "load_runtime", return_value=copy.deepcopy(cfg)), \
        patch.object(train_week2, "resolve_run_config", side_effect=lambda value, *_: value), \
        patch.object(train_week2, "Artifacts", return_value=artifacts):
    train_week2.main()
