"""Compare the native G5 class or exported logits with a supplied CPU-fp32 probe."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--bundle', type=Path, default=Path(__file__).resolve().parent)
source = parser.add_mutually_exclusive_group(required=True)
source.add_argument('--repo', type=Path, help='Lab checkout containing merged #765 and #717')
source.add_argument('--candidate-logits', type=Path, help='Exported [2,32,131072] logits as a .npy file')
parser.add_argument('--out', type=Path)
args = parser.parse_args()
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
probe = json.loads((args.bundle/'probe_inputs.json').read_text())
expected = json.loads((args.bundle/'probe_results.json').read_text())
ids = torch.tensor(probe['input_ids'], dtype=torch.long)
valid = torch.tensor(probe['valid'], dtype=torch.bool)
with np.load(args.bundle/'probe_reference.npz', allow_pickle=False) as z:
    reference = torch.from_numpy(z['logits'].copy())
if args.repo:
    sys.path.insert(0, str(args.repo/'teams/05-architecture/harness'))
    from safetensors.torch import load_file
    from train_week2 import model_hash
    from week2.model import LanguageModel
    manifest = json.loads((args.bundle/'manifest.json').read_text())
    state = load_file(str(args.bundle/'model.safetensors'), device='cpu')
    model = LanguageModel(manifest['config']['model'], state['embedding.rows'].numpy(),
                          state['embedding.lengths'].numpy()).eval()
    model.load_state_dict(state, strict=True)
    actual_hash = model_hash(model)
    if actual_hash != expected['model_sha256']:
        raise ValueError('Native model hash differs from the supplied checkpoint')
    with torch.no_grad():
        logits = model(ids, valid)
else:
    logits = torch.from_numpy(np.load(args.candidate_logits, allow_pickle=False)).float()
if logits.shape != reference.shape or not bool(torch.isfinite(logits).all()):
    raise ValueError('Candidate logits must have the reference shape and be finite')
delta = (logits-reference).abs()
row_scale = reference.abs().amax(-1, keepdim=True).clamp_min(1e-30)
nll = float(F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(), ids[:, 1:].reshape(-1)))
result = {
    'reference':'native CPU float32, eval, one thread, no autocast',
    'shape':list(logits.shape),
    'max_abs_logit_difference':float(delta.max()),
    'max_difference_relative_to_position_max':float((delta/row_scale).max()),
    'logit_rmse':float((logits-reference).double().square().mean().sqrt()),
    'top1_agreement':float((logits.argmax(-1)==reference.argmax(-1)).double().mean()),
    'mean_next_token_nll':nll,
    'mean_next_token_nll_difference':nll-expected['cpu_fp32_mean_next_token_nll'],
    'acceptance_note':'Compare with agreed G12 export tolerances. CPU-fp32 and CUDA-bf16 are different numeric references.',
}
payload = json.dumps(result, indent=2)+'\n'
print(payload)
if args.out:
    args.out.write_text(payload, encoding='utf8')
