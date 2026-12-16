from pathlib import Path
import sys,json,numpy as np,torch
root=Path('outputs/g5-week2-harness').resolve();t=root/'teams/05-architecture';sys.path.insert(0,str(t/'harness'));sys.path.insert(0,'D:/github_repos/shivanshu/era-v5-lab/teams/04-ke2/src')
from week2.artifacts import Artifacts
from week2.model import KE2
from ke2.codec import encode_f64
art=Artifacts(root/'local_artifacts/tokenizer_v0.json',root/'local_artifacts/raw_table_v0_P32.npz')
ids=np.array([0,36,5258,130725,130726,130822,130823,131071,int(np.argmax(art.lengths))])
torch.manual_seed(1234);layer=KE2(art.bytes,art.lengths,16)
actual=layer.projected(torch.tensor(ids))
ref=encode_f64(art.bytes[ids],art.lengths[ids],32)
expected=torch.tensor(ref)@layer.projection.weight.double().t()
rel=float(torch.linalg.vector_norm(actual.double()-expected)/torch.linalg.vector_norm(expected))
gain=torch.randn_like(actual);(actual*gain).sum().backward()
expected_grad=gain.double().t()@torch.tensor(ref)
grel=float(torch.linalg.vector_norm(layer.projection.weight.grad.double()-expected_grad)/torch.linalg.vector_norm(expected_grad))
report={'reference':'G4 ke2.codec.encode_f64 from lead checkout 5730f97','sampled_token_ids':ids.tolist(),'real_tokenizer_sha256':art.tokenizer_sha,'max_sampled_byte_length':int(art.lengths[ids].max()),'output_relative_l2_error':rel,'projection_gradient_relative_l2_error':grel,'tolerance_relative_l2':1e-5,'pass':rel<1e-5 and grel<1e-5}
(t/'results/harness_week2/g4_reference_comparison.json').write_text(json.dumps(report,indent=2),encoding='utf8');print(json.dumps(report))
assert report['pass']
