Real-text p1536 parity supplement — 24 Nov 2026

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
