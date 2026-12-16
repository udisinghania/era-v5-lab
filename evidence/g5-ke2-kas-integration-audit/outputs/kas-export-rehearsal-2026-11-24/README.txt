G5 synthetic KAS export rehearsal â€” 24 Nov 2026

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
a separately labelled ablation for the instructor's decision. These seeded random
IDs are a numerical parity probe, not held-out language data: do not interpret
their NLL change as the quality impact of dropping the bias. Use the agreed
held-out evaluation for any quality decision.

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
