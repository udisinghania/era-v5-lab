# EXP-1 CPU job evidence

Actual checkout commit: a163b14f368455cfae37248bbdab68ac91958c5f.

All five EXP-1 configs exercised through harness/train_week2.py. See commands.json for exact executed commands; environment.json binds source hashes and installed packages. Logs and each run's manifest, metrics, losses and summary are retained.

Scope: T1 dimensions and 131072 vocabulary; CPU FP32; two updates, sequence 8, batch 1; synthetic train and held-out fixtures included. Default smoke preserves main norm_eps 1e-5 without a resolution. This is same-script integration evidence for a job request, not an official training or held-out result. Official inputs and approval are still required.

The downloadable evidence archive excludes the large checkpoint and software/assets. The local segment/checkpoint.pt is retained separately for resume evidence. Other attention/Muon paths are outside this checkout and this verification.
