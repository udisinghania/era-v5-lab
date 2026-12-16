# G9 ARC Kaggle code-only pack

Source: lab checkout 837769fc6642643c2085d89b7a8984d36cc3f285 (3 Nov).
Official source files are unchanged; source hashes and Git-byte comparisons are recorded.
Upload this ZIP as a private Kaggle Dataset and attach it to g9_arc_challenge_kaggle.ipynb.
The notebook is supplied separately. No model weights or benchmark data are bundled.
The pinned weights and dataset are downloaded in Kaggle with Internet enabled.

Prerequisite: #198 is not in this checkout; confirm its merge before enabling evaluation.
One GPU, no DDP. The wrapper's nvidia-smi metadata helper may report an error when
multiple physical GPUs are returned; the notebook separately records GPU information.
This does not justify modifying scoring or silently changing precision.
Keep working Kaggle PyTorch; pinned non-torch requirements may fail if incompatible.
No Kaggle execution, GPU success, model download or score reproduction has been tested here.

After running: post results.json + SHA256 in G9 chat. Commit only the reviewed
results/rotation_checks.md row, not this pack, weights, caches, raw outputs or notebook.
