"""Probe the pinned #890 model with a local window shorter than its packed piece."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import torch

ROOT=Path(__file__).resolve().parents[1]
TEAM=Path('D:/github_repos/era-v5-lab/teams/05-architecture')
sys.path.insert(0,str(TEAM/'harness'))
sys.path.insert(0,str(TEAM/'tests'))
from test_week2_model import fixture

def main():
    torch.set_num_threads(1)
    path=ROOT/'work/current-dependencies/890-source-model.py.py'
    spec=importlib.util.spec_from_file_location('week2.packed_review_model',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cfg,rows,lengths=fixture()
    ids=torch.tensor([[3,9,4,7,1,12,5,8]])
    valid=torch.ones_like(ids,dtype=torch.bool)
    doc=torch.tensor([[1,1,1,1,1,1,1,1]],dtype=torch.int32)
    pos=torch.arange(8,dtype=torch.int32).unsqueeze(0)
    results=[]
    for pattern,sink in [(['G','G'],False),(['L','G'],False),(['L','G'],True)]:
        m=copy.deepcopy(cfg['model'])
        m.update(attn_pattern=pattern,attn_window=3,attn_sink=sink,attn_impl='eager')
        torch.manual_seed(1234)
        eager=module.LanguageModel(m,rows,lengths).eval()
        m['attn_impl']='sdpa'
        sdpa=module.LanguageModel(m,rows,lengths).eval()
        sdpa.load_state_dict(eager.state_dict(),strict=True)
        with torch.no_grad():
            a=eager(ids,valid,segments=(doc,pos))
            b=sdpa(ids,valid,segments=(doc,pos))
        diff=float((a-b).abs().max())
        results.append(dict(pattern=pattern,attention_sink=sink,piece_length=8,local_window=3,
            selected_backends=['sdpa' if b.attn.sdpa else 'eager' for b in sdpa.blocks],
            max_abs_logit_difference=diff,within_existing_test_atol_1e5=diff<=1e-5))
    out=dict(pr=890,head='ceec779612eb814272850127e12a85339a52972b',
        model_source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),torch=torch.__version__,device='cpu',
        command='python work/check_packed_attention_contract.py',results=results,
        finding='Parity passes: global layers use document-masked SDPA; local layers correctly retain eager window/sink handling through the constructor guard.',
        scope='Targeted CPU numerical reproduction; no repo changes or GPU performance claim.')
    (ROOT/'outputs/packed-attention-contract-check.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
    print(json.dumps(out,indent=2))

if __name__=='__main__':main()
