"""Create an authored-text parity supplement to the already shared synthetic bundle."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

import numpy as np
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

root = Path(__file__).resolve().parents[1]
repo = root / 'work/g5-validation-only'
original = root / 'outputs/kas-export-rehearsal-2026-11-24'
out = root / 'outputs/kas-real-text-probe-2026-11-24'
out.mkdir(exist_ok=False)
tokenizer_path = root / 'work/inputs/p1536-tokenizer.json'
sha = lambda p: hashlib.file_digest(p.open('rb'), 'sha256').hexdigest()
def write(name, data):
    (out / name).write_bytes((json.dumps(data, ensure_ascii=False, indent=2) + '\n').encode('utf8'))

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
sys.path.insert(0, str(repo / 'teams/05-architecture/harness'))
from week2.model import LanguageModel
from train_week2 import model_hash

manifest = json.loads((original / 'manifest.json').read_text())
expected = json.loads((original / 'probe_results.json').read_text())
assert sha(tokenizer_path) == manifest['artifacts']['tokenizer_sha256']
tokenizer = Tokenizer.from_file(str(tokenizer_path))
tokenizer.no_padding()
tokenizer.no_truncation()
bos = tokenizer.token_to_id('<|begin_of_text|>')
assert bos is not None
state = load_file(str(original / 'model.safetensors'), device='cpu')
model = LanguageModel(manifest['config']['model'], state['embedding.rows'].numpy(),
                      state['embedding.lengths'].numpy()).eval()
model.load_state_dict(state, strict=True)
assert model_hash(model) == expected['model_sha256']
texts = [
    ('english', 'The train arrived on time. We walked home together.'),
    ('python', 'def add(a, b):\n    return a + b\n'),
    ('hindi', '\u0928\u092e\u0938\u094d\u0924\u0947\u0964 \u0906\u091c \u092e\u094c\u0938\u092e \u0905\u091a\u094d\u091b\u093e \u0939\u0948\u0964'),
]
cases, arrays = [], {}
for case_id, text in texts:
    normalized = tokenizer.normalizer.normalize_str(text)
    targets = tokenizer.encode(text, add_special_tokens=False).ids
    assert 1 <= len(targets) <= manifest['config']['model']['block_size']
    reconstructed = b''.join(state['embedding.rows'][i, :int(state['embedding.lengths'][i])].numpy().astype(np.uint8).tobytes() for i in targets)
    assert reconstructed == normalized.encode('utf8'), case_id
    inputs = [bos] + targets[:-1]
    x = torch.tensor([inputs], dtype=torch.long)
    valid = torch.ones_like(x, dtype=torch.bool)
    y = torch.tensor([targets], dtype=torch.long)
    with torch.no_grad():
        logits = model(x, valid).float()
        nll_sum = float(torch.nn.functional.cross_entropy(logits.reshape(-1, model.head.out_features), y.reshape(-1), reduction='sum'))
    assert bool(logits.isfinite().all())
    arrays[case_id] = logits.numpy()
    cases.append(dict(case_id=case_id, text=text, normalized_text=normalized,
                      input_ids=[inputs], target_ids=[targets], valid=[len(inputs)*[True]],
                      target_count=len(targets), raw_utf8_bytes=len(text.encode('utf8')),
                      normalized_utf8_bytes=len(normalized.encode('utf8')),
                      logits_shape=list(logits.shape), native_nll_sum=nll_sum,
                      native_mean_nll=nll_sum / len(targets)))
np.savez_compressed(out / 'probe_reference.npz', **arrays)
write('probe_inputs.json', dict(scope='Authored English/code/Hindi text; parity only, not official held-out data or a quality evaluation.',
    tokenizer_sha256=sha(tokenizer_path), bos_id=bos, vocab_size=131072,
    boundary_policy='Document-isolated, BOS predicts first text token; score every text token. No EOS, padding or truncation. Use IDs verbatim.', cases=cases))
write('checkpoint_link.json', dict(original_bundle='kas-export-rehearsal-2026-11-24.zip',
    checkpoint='model.safetensors in the original bundle', checkpoint_file_sha256=sha(original / 'model.safetensors'),
    native_model_sha256=expected['model_sha256'], original_manifest_sha256=sha(original / 'manifest.json'),
    tokenizer_sha256=sha(tokenizer_path), checkpoint_scope='Three-step synthetic checkpoint, NOT Dry Run 2.',
    reference=dict(device='cpu', dtype='float32', autocast=False, threads=1, torch=str(torch.__version__),
                   eval=True, head_unigram='preserved from checkpoint', router_selection_bias='preserved from checkpoint')))
shutil.copyfile(original / 'manifest.json', out / 'manifest.json')
shutil.copyfile(root / 'work/verify_kas_real_text_probe.py', out / 'verify_probe.py')
(out / 'README.txt').write_bytes(('''Real-text p1536 parity supplement — 24 Nov 2026

Use with the already shared kas-export-rehearsal-2026-11-24.zip. No new weights
are included. checkpoint_link.json pins that exact synthetic checkpoint and
manifest. This is NOT a Dry Run 2 checkpoint and not an official held-out set.

Three original short texts cover English prose, Python, and Hindi. Frozen
p1536 tokenization is hash checked. Raw checkpoint bytes reconstruct the
normalized text exactly. No truncation, EOS or padding. Input is BOS plus all
but the last text token; targets are every text token, matching G5's document
boundary policy. Each case fits the checkpoint's context limit of 32 tokens.
Use supplied input_ids, target_ids and valid verbatim; do not retokenize or
insert another BOS. Each NPZ key is a case_id with logits [1, tokens, 131072].

Native reference: CPU fp32, one thread, eval, no autocast or vocabulary dropout.
Preserve trained unigram and router selection bias. Compare any bias-removal
ablation separately; these authored texts cannot establish held-out quality
or Gate 4 acceptance. Use G12's agreed precision tolerances.

Native replay:
  python verify_probe.py --repo PATH_TO_LAB --checkpoint PATH_TO_ORIGINAL/model.safetensors --out replay.json
Export comparison (NPZ keys/shapes must match probe_reference.npz):
  python verify_probe.py --candidate-logits exported_logits.npz --out comparison.json

No tokenizer download is needed for replay: input IDs are provided. The lab
checkout needs the merged public #765/#717 codec fixture and G3 count artifacts.
SHA256SUMS and this supplement's text files use LF line endings.
''').encode('utf8'))
print(json.dumps(dict(output=str(out), cases=[(c['case_id'], c['target_count'], c['native_mean_nll']) for c in cases]), indent=2), flush=True)
