"""Inspect the supported Team 7 weight exchange, without claiming a G12 HF fold."""
import json
from pathlib import Path
import sys
import torch

repo = Path(__file__).parent / 'kas-validation'
root = Path(__file__).parent / 'kas-validation-evidence/cuda-after-nccl-fix'
sys.path[:0] = [str(repo/'teams/05-architecture/harness'), str(repo/'teams/07-infrastructure')]
from ckpt.ckpt import export_safetensors
from safetensors.torch import load_file
from train_week2 import model_hash
from week2.kas_v2 import checkpoint_probe
from week2.model import LanguageModel
import numpy as np

manifest = json.loads((root/'cuda-resumed/manifest.json').read_text())
config = manifest['config']['model']
with np.load(repo/'teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz') as table:
    rows, lengths = table['bytes'].copy(), table['lengths'].copy()

def factory():
    return LanguageModel(config, rows, lengths)

output = root/'model.safetensors'
info = export_safetensors(str(root/'store/kas-cuda-validation').replace('\\','/'), factory, checkpoint_probe, str(output))
model = factory()
model.load_state_dict(load_file(str(output)), strict=True)
expected = json.loads((root/'cuda-resumed/summary.json').read_text())['final_model_sha256']
actual = model_hash(model)
pointer = json.loads((root/'store/kas-cuda-validation/latest.json').read_text())
saved = json.loads((root/'store/kas-cuda-validation'/pointer['path']/'MANIFEST.json').read_text())
result = {'step':info['step'], 'strict_load':True, 'native_model_hash':expected,
          'exported_model_hash':actual, 'weights_match':actual==expected,
          'saved_probe_devices':list(saved['probe_loss']), 'export_probe_device':'cpu',
          'same_device_probe_available':'cpu' in saved['probe_loss'],
          'scope':'Team 7 safetensors weight exchange, not a G12 folded HF export'}
(root/'safetensors-report.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2),flush=True)
assert result['weights_match']
