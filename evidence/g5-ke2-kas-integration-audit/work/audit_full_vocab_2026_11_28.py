import json
from pathlib import Path
import sys
import numpy as np
import torch

root = Path(__file__).resolve().parent
snapshot = root / 'main-kas-audit-2026-11-28'
sys.path.insert(0, str(snapshot / 'teams/05-architecture/harness'))
from week2.kas_v2 import KASCodec, KASInput, KASHead, initialize_prior, FIXTURE
torch.set_num_threads(1)
torch.manual_seed(1234)
with np.load(snapshot / 'teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz') as table:
    rows, lengths = table['bytes'].copy(), table['lengths'].copy()
with np.load(FIXTURE) as fixture:
    fixture_rows = len(fixture['bytes'])
codec = KASCodec()
embedding = KASInput(rows, lengths, 512, codec)
head = KASHead(rows, lengths, 512, codec).eval()
prior = initialize_prior(head, {})
ids = torch.tensor([[0, 47, 48, 1000, 65536, 130822, 131071]])
with torch.no_grad():
    encoded = embedding(ids)
    logits = head(encoded)
assert logits.shape == (1, 7, 131072)
assert torch.isfinite(logits).all()
assert head.tok_u.shape == (131072, 64)
assert head.unigram.shape == (131072,)
assert head.W_out.shape == (512, 2048)
assert embedding.rows.shape == (131072, 32)
result = dict(main_commit='317b31f395407e233f265ae842a50a94acf37505',
    fixture_sample_rows=fixture_rows, codec_G=list(codec.G.shape), codec_Phi=list(codec.Phi.shape),
    runtime_raw_rows=list(embedding.rows.shape), input_projection=list(embedding.projection.weight.shape),
    output_projection=list(head.W_out.shape), rank64_terms=[list(head.tok_u.shape), list(head.tok_c.shape)],
    unigram=list(head.unigram.shape), input_ids=ids.tolist(), output_logits=list(logits.shape),
    finite=True, prior_identity=prior,
    note='Current main constructs a full-vocabulary head from the real raw table; only G/Phi are read from the 48-token integration fixture. This is a CPU diagnostic, not proof of the remote run code revision.')
out = root.parent / 'outputs/main-kas-full-vocab-audit-2026-11-28.json'
out.write_text(json.dumps(result, indent=2) + '\n', encoding='utf8')
print(json.dumps(result, indent=2))
