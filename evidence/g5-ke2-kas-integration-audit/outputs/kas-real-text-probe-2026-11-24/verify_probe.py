"""Replay the native checkpoint or compare exported real-text probe logits."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--bundle', type=Path, default=Path(__file__).resolve().parent)
g = p.add_mutually_exclusive_group(required=True)
g.add_argument('--repo', type=Path)
g.add_argument('--candidate-logits', type=Path)
p.add_argument('--checkpoint', type=Path)
p.add_argument('--out', type=Path)
a = p.parse_args()
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
probe = json.loads((a.bundle / 'probe_inputs.json').read_text(encoding='utf8'))
link = json.loads((a.bundle / 'checkpoint_link.json').read_text(encoding='utf8'))
if a.repo:
    if not a.checkpoint:
        p.error('--checkpoint is required with --repo')
    with a.checkpoint.open('rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == link['checkpoint_file_sha256'], 'Wrong checkpoint'
    sys.path.insert(0, str(a.repo / 'teams/05-architecture/harness'))
    from safetensors.torch import load_file
    from week2.model import LanguageModel
    manifest = json.loads((a.bundle / 'manifest.json').read_text(encoding='utf8'))
    state = load_file(str(a.checkpoint), device='cpu')
    model = LanguageModel(manifest['config']['model'], state['embedding.rows'].numpy(), state['embedding.lengths'].numpy()).eval()
    model.load_state_dict(state, strict=True)
candidate = np.load(a.candidate_logits, allow_pickle=False) if a.candidate_logits else None
results = []
with np.load(a.bundle / 'probe_reference.npz', allow_pickle=False) as reference:
    if candidate is not None and set(candidate.files) != set(reference.files):
        raise ValueError('Candidate NPZ must have exactly the reference case_id keys')
    for c in probe['cases']:
        key = c['case_id']
        ref = torch.from_numpy(reference[key])
        with torch.no_grad():
            logits = model(torch.tensor(c['input_ids']), torch.tensor(c['valid'])) if a.repo else torch.from_numpy(candidate[key]).float()
            if logits.shape != ref.shape or not bool(logits.isfinite().all()):
                raise ValueError(f'Wrong shape or non-finite logits for {key}')
            nll = float(torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), torch.tensor(c['target_ids']).reshape(-1), reduction='sum'))
            delta = (logits - ref).abs()
            results.append(dict(case_id=key, target_count=c['target_count'],
                max_abs_logit_difference=float(delta.max()),
                logit_rmse=float((logits-ref).double().square().mean().sqrt()),
                top1_agreement=float((logits.argmax(-1) == ref.argmax(-1)).double().mean()),
                mean_nll=nll/c['target_count'], mean_nll_difference=(nll-c['native_nll_sum'])/c['target_count']))
if candidate is not None:
    candidate.close()
payload = json.dumps(dict(scope=probe['scope'], results=results,
    acceptance_note='Apply agreed G12 tolerances. This does not establish held-out quality or Gate 4 acceptance.'), indent=2) + '\n'
print(payload)
if a.out:
    a.out.write_bytes(payload.encode('utf8'))
