"""Package original G5 synthetic weights and portable probe evidence outside git."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file

work = Path(__file__).parent
repo = work/'g5-validation-only'
origin = work/'kas-validation-evidence/cuda-after-nccl-fix'
bundle = work.parent/'outputs/kas-export-rehearsal-2026-11-24'
bundle.mkdir(exist_ok=False)
sys.path.insert(0,str(repo/'teams/05-architecture/harness'))
from train_week2 import model_hash
from week2.model import LanguageModel

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
for src, dest in (
    (origin/'model.safetensors','model.safetensors'),
    (origin/'cuda-resumed/manifest.json','manifest.json'),
    (origin/'cuda-resumed/summary.json','summary.json'),
    (work/'verify_kas_export_probe.py','verify_probe.py'),
):
    shutil.copyfile(src,bundle/dest)
manifest = json.loads((bundle/'manifest.json').read_text())
summary = json.loads((bundle/'summary.json').read_text())
config = manifest['config']['model']
(bundle/'model_config.json').write_text(json.dumps({'model':config},indent=2)+'\n',encoding='utf8')
state = load_file(str(bundle/'model.safetensors'),device='cpu')
model = LanguageModel(config,state['embedding.rows'].numpy(),state['embedding.lengths'].numpy()).eval()
model.load_state_dict(state,strict=True)
digest = model_hash(model)
assert digest == summary['final_model_sha256']
ids = torch.randint(0,model.head.out_features,(2,32),generator=torch.Generator().manual_seed(1234))
valid = torch.ones_like(ids,dtype=torch.bool)
with torch.no_grad():
    logits = model(ids,valid)
    nll = float(F.cross_entropy(logits[:, :-1].reshape(-1,model.head.out_features).float(),ids[:, 1:].reshape(-1)))
assert bool(torch.isfinite(logits).all())
np.savez_compressed(bundle/'probe_reference.npz',logits=logits.numpy(),top1=logits.argmax(-1).numpy())
probe = {'input_ids':ids.tolist(),'valid':valid.tolist(),'seed':1234,
         'context_length':32,'vocab_size':131072,
         'instructions':'Use the IDs verbatim; do not tokenize text or insert BOS/EOS. Eval mode, no vocabulary dropout. All valid entries are true.',
         'nll_definition':'Mean cross-entropy of logits[:, :-1] against input_ids[:, 1:] (62 next-token pairs).'}
(bundle/'probe_inputs.json').write_text(json.dumps(probe,indent=2)+'\n',encoding='utf8')
pointer = json.loads((origin/'store/kas-cuda-validation/latest.json').read_text())
committed = json.loads((origin/'store/kas-cuda-validation'/pointer['path']/'MANIFEST.json').read_text())
router = {key:float(value.abs().max()) for key,value in state.items() if key.endswith('.router_bias')}
result = {'model_sha256':digest,'cpu_fp32_mean_next_token_nll':nll,
          'cpu_fp32_mean_next_token_nll_hex':nll.hex(),
          'reference_dtype':'float32','reference_device':'cpu','autocast':False,'threads':1,
          'torch':str(torch.__version__),'logits_shape':list(logits.shape),
          'training_step':summary['steps'],'scope':'Synthetic three-step export rehearsal, not a quality checkpoint or full Dry Run 2',
          'saved_checkpoint_probe_bits_by_device':committed['probe_loss'],
          'probe_note':'The saved training probe used CUDA/bf16; CPU-fp32 reference above is newly computed and is not claimed bit-equal to it.',
          'router_bias_max_abs_by_layer':router,'router_bias_active':config['moe']['bias_gamma']!=0 and any(router.values()),
          'head_unigram_max_abs':float(state['head.unigram'].abs().max()),
          'tokenizer_sha256':manifest['artifacts']['tokenizer_sha256']}
(bundle/'probe_results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
readme = '''G5 synthetic KAS export rehearsal — 24 Nov 2026

This is Udit's own synthetic-data three-step T2 checkpoint, not private G4
reference weights and not a quality or full Dry Run 2 result.

Files
- model.safetensors: weight-only native G5 state, full 131072 vocabulary.
- manifest.json: original G5 run manifest, with resolved config and artifact pins.
- summary.json: original step-3 summary and native model hash.
- model_config.json: model-only spec for an exporter's --spec argument.
- probe_inputs.json: fixed raw token IDs and validity mask (2 x 32).
- probe_reference.npz: native CPU-fp32 logits [2,32,131072] and top-1 IDs.
- probe_results.json: expected CPU-fp32 mean NLL and router/unigram diagnostics.
- verify_probe.py: native-class replay or comparison with exported logits (.npy).
- native_probe_verification.json: replay result on the preparation machine.
- SHA256SUMS: checksums of the bundle files.

Model and dependencies
T2: 8 layers, width 512, 16 routed plus 1 shared expert, top-2, FFN 768,
176398881 parameters. KAS V2 uses the shared 2048 codec and independent learned
input/output projections. Training used bf16 autocast with float32 parameters,
context 32, batch 2/microbatch 1, TST off and optional head SGD off.

Use the lab checkout containing merged #765/#717. The entry point is
week2.model.LanguageModel with the manifest's model config; legacy KE2 alone
is the old input path. The state supplies embedding.rows/lengths and codec.G/Phi.
The public #765 fixture and G3 count files must still exist for construction.
No tokenizer file is needed for this ID-only probe; if tokenizing other text,
use G3's frozen p1536 release matching the manifest. Local paths inside the
original manifest describe the source machine and can be replaced on your host.

Baseline parity
Use eval mode, disabling vocabulary dropout. Preserve the checkpoint's trained
head.unigram, length-indexed beta and rank-64 terms. Do not replace them with a
fresh initialization. The output scores use M_pos, not a second Phi transform.
The checkpoint has active expert-selection router_bias values. Preserve their
selection-only semantics; adding them into gate-weight scores changes the model.

First compare the bias-preserving export with the native reference. Report
max absolute/row-relative logit error, top-1 agreement and mean-NLL difference
using the agreed G12 tolerances. G4's small float64 fixture tolerance is not
automatically a full-model/bf16 export tolerance. Keep unigram-bias removal as
a separately labelled ablation for the instructor's decision.

Probe
The input IDs are the same seeded (1234) [2,32] definition as G5's checkpoint
probe. Do not add BOS/EOS, retokenize, change the mask or change positions.
NLL scores positions 0..30 against input IDs 1..31, 62 targets in total.
The provided full logits use CPU float32, one thread and no autocast. Do not
compare their bits to the original CUDA/bf16 checkpoint probe.

Run from the extracted bundle (install the G5 runtime requirements):
  python verify_probe.py --repo PATH_TO_LAB --out replay.json
  python verify_probe.py --candidate-logits exported_logits.npy --out comparison.json

The safetensors file is a native model state, not a folded Hugging Face export
and not an optimizer/resume checkpoint. Point the exporter at model.safetensors
with --spec manifest.json (or model_config.json). Final HF/GGUF export validation
remains with G12. Large weights are deliberately outside the git repository.
'''
(bundle/'README.txt').write_text(readme,encoding='utf8')
print(json.dumps({'bundle':str(bundle),'model_sha256':digest,'cpu_fp32_mean_nll':nll,
                  'active_router_bias':result['router_bias_active'],
                  'max_router_bias':max(router.values(),default=0)},indent=2),flush=True)
