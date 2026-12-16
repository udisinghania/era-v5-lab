from pathlib import Path
import sys,json,hashlib,math,contextlib
import torch

torch.set_num_threads(1)
torch.manual_seed(1234)
torch.use_deterministic_algorithms(True)
team=Path('D:/github_repos/era-v5-lab/teams/05-architecture')
sys.path.insert(0,str(team/'harness'))
from week2.artifacts import Artifacts
from week2.data import DocumentWindows,BatchStream
from week2.evaluation import evaluate
from week2.model import LanguageModel

out=Path('outputs/g5-dummy-heldout-integration');out.mkdir(exist_ok=True)
rows=[{'id':'synthetic-en','text':'The blue bird rests.'},
      {'id':'synthetic-hi','text':'यह एक छोटा परीक्षण है।'},
      {'id':'synthetic-code','text':'def add(a, b):\n    return a + b\n'},
      {'id':'synthetic-window','text':'Window boundary check. '*4}]
path=out/'heldout_dummy.jsonl'
path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf8')
assets=Path('outputs/team5-pilot-tokenizer-v0-2026-11-01/artifacts')
a=Artifacts(assets/'tokenizer_v0.json',assets/'raw_table_v0_P32.npz')
ds=DocumentWindows(path,a,seq_len=16,require_ids=True)
assert ds.raw_bytes==sum(len(r['text'].encode()) for r in rows)
assert ds.tokens==sum(len(a.encode(r['text'])) for r in rows)
assert len(ds.windows)>len(rows)
b1=BatchStream(ds,2,1234);b2=BatchStream(ds,2,1234)
assert all(torch.equal(x,y) for _ in range(4) for x,y in zip(b1.next('cpu'),b2.next('cpu')))

class Uniform(torch.nn.Module):
    def forward(self,x,valid):return torch.zeros(*x.shape,131072)

uniform=evaluate(Uniform(),ds,2,'cpu',contextlib.nullcontext)
expected=ds.tokens*math.log(131072)/math.log(2)/ds.raw_bytes
assert math.isclose(uniform['val/bpb'],expected,rel_tol=1e-6)
spec=dict(n_embd=16,n_layer=1,n_head=2,n_kv_head=1,rope_theta=10000.,norm_eps=1e-6,
          vocab_size=131072,mtp=False,head_mode='projected_ke2_tied',head_weight_chunk_size=512,
          moe=dict(ffn_hidden=32,num_experts=4,top_k=2,num_shared=1,bias=False))
model=LanguageModel(spec,torch.tensor(a.bytes),torch.tensor(a.lengths))
model.train()
before={k:v.clone() for k,v in model.state_dict().items()};rng=torch.get_rng_state().clone()
r1=evaluate(model,ds,2,'cpu',contextlib.nullcontext)
r2=evaluate(model,ds,2,'cpu',contextlib.nullcontext)
assert r1==r2 and model.training and torch.equal(rng,torch.get_rng_state())
assert all(torch.equal(v,before[k]) for k,v in model.state_dict().items())
assert all(p.grad is None for p in model.parameters())
assert all(math.isfinite(v) for v in r1.values())
result=dict(status='PASS',purpose='Synthetic integration only; NOT official holdout, no G9 clearance',
            imported_harness=str(team/'harness'),documents=ds.document_count,windows=len(ds.windows),
            tokens=ds.tokens,utf8_bytes=ds.raw_bytes,fixture_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            uniform_expected_bpb=expected,uniform_observed_bpb=uniform['val/bpb'],native_model=r1,
            checks=['exact UTF8 roundtrip','long document window coverage','padding exclusion',
                    'seeded batch identity','independent analytic uniform BPB','full-vocabulary tied native model evaluation',
                    'identical repeated evaluation','RNG restored','training mode restored','weights unchanged','no gradients','finite metrics'],
            limitations=['Reduced diagnostic backbone, not T1/T2/T3','No training or checkpoint test','No official holdout or G9 evidence','Target checkout plan mismatch not bypassed for training'])
(out/'integration_result.json').write_text(json.dumps(result,indent=2),encoding='utf8')
(out/'README.md').write_text('# Synthetic heldout integration fixture\n\nOnly for local harness checks. Not released evaluation data, not G9-cleared and not an experiment result. Keep outside the submission. See integration_result.json for scope and results.\n',encoding='utf8')
print(json.dumps(result,indent=2))

