from pathlib import Path
T=Path('outputs/g5-week2-harness/teams/05-architecture')
(T/'harness/week2/__init__.py').write_text('"""Week-2 harness; accepted Week-1 entry point remains unchanged."""\n')
(T/'harness/week2/artifacts.py').write_text('''"""Strict tokenizer-v0 and G4 v2 raw-table integrity checks."""
from pathlib import Path
import hashlib
import json
import numpy as np
from tokenizers import Tokenizer

V0_SHA256 = "2de039f20d17afd17615095c406c43087359673b767ed0fe2c480b995f2af8e5"

def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1024*1024), b""):h.update(block)
    return h.hexdigest()

class Artifacts:
    def __init__(self, tokenizer_path, table_path, expected_tokenizer_sha=V0_SHA256, expected_vocab=131072):
        self.tokenizer_sha=sha256(tokenizer_path)
        if self.tokenizer_sha!=expected_tokenizer_sha:
            raise ValueError("Tokenizer identity mismatch: v0 must not silently become baseline/v0.1/v2")
        self.tokenizer=Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.no_padding();self.tokenizer.no_truncation()
        if self.tokenizer.get_vocab_size(with_added_tokens=True)!=expected_vocab:
            raise ValueError("Vocabulary mismatch")
        with np.load(table_path,allow_pickle=False) as z:
            if int(z["format_version"])!=2 or str(z["kind"])!="raw":
                raise ValueError("Expected Team 4 format-v2 RAW table, not decoded-token bytes")
            if str(z["tokenizer_sha256"])!=self.tokenizer_sha:
                raise ValueError("G4 table belongs to a different tokenizer: rebuild with G4 tool")
            self.bytes=z["bytes"].copy();self.lengths=z["lengths"].copy();self.pos_dim=int(z["pos_dim"])
            recorded=str(z["table_sha256"])
            if int(z["n_truncated"])!=0:raise ValueError("Truncated table cannot give exact heldout bytes")
        if self.bytes.dtype!=np.uint8 or self.lengths.dtype!=np.int16:
            raise ValueError("Invalid table dtype")
        if self.bytes.shape!=(expected_vocab,self.pos_dim) or self.lengths.shape!=(expected_vocab,):
            raise ValueError("Invalid table shape")
        if np.any(self.lengths<=0) or np.any(self.lengths>self.pos_dim):raise ValueError("Invalid byte lengths")
        h=hashlib.sha256(f"ke2-table-v2|raw|{self.pos_dim}|".encode())
        h.update(np.ascontiguousarray(self.bytes).tobytes());h.update(np.ascontiguousarray(self.lengths).tobytes())
        if h.hexdigest()!=recorded:raise ValueError("Table content hash mismatch")
        self.table_content_sha=recorded;self.table_file_sha=sha256(table_path)
        self.bos_id=self.tokenizer.token_to_id("<|begin_of_text|>")
        self.pad_id=self.tokenizer.token_to_id("<|pad|>")
        if self.bos_id is None or self.pad_id is None:raise ValueError("Missing actual BOS/PAD IDs")

    def encode(self,text):
        if not isinstance(text,str):raise ValueError("Expected a text string")
        ids=self.tokenizer.encode(text,add_special_tokens=False).ids
        raw=b"".join(self.bytes[i,:int(self.lengths[i])].tobytes() for i in ids)
        if raw!=text.encode("utf8"):
            raise ValueError("Tokenizer/table does not exactly reconstruct source UTF-8; BPB would be invalid")
        return ids

    def identity(self):
        return dict(tokenizer_sha256=self.tokenizer_sha,table_file_sha256=self.table_file_sha,
                    table_content_sha256=self.table_content_sha,vocab_size=len(self.lengths),
                    pos_dim=self.pos_dim,bos_id=self.bos_id,pad_id=self.pad_id)
''',encoding='utf8')
(T/'harness/week2/data.py').write_text('''"""Document-isolated teacher forcing; every text token/byte scored once."""
from pathlib import Path
import json
import torch

def read_texts(path):
    path=Path(path)
    if path.suffix==".jsonl":
        with path.open(encoding="utf8",errors="strict") as f:
            for n,line in enumerate(f,1):
                if not line.strip():continue
                obj=json.loads(line)
                if not isinstance(obj,dict) or not isinstance(obj.get("text"),str):
                    raise ValueError(f"{path}:{n}: expected text string")
                yield obj["text"]
    elif path.suffix==".txt":
        yield path.read_text(encoding="utf8",errors="strict")
    else:raise ValueError("Week-2 byte-auditable input supports JSONL text documents or UTF-8 TXT")

class DocumentWindows:
    def __init__(self,path,artifacts,seq_len):
        self.windows=[];self.raw_bytes=0;self.tokens=0
        self.pad_id=artifacts.pad_id;self.seq_len=seq_len
        for text in read_texts(path):
            ids=artifacts.encode(text)
            self.raw_bytes+=len(text.encode("utf8"));self.tokens+=len(ids)
            for start in range(0,len(ids),seq_len):
                target=ids[start:start+seq_len]
                previous=artifacts.bos_id if start==0 else ids[start-1]
                inputs=[previous]+target[:-1]
                lengths=[int(artifacts.lengths[i]) for i in target]
                self.windows.append((inputs,target,lengths))
        if not self.windows or not self.raw_bytes:raise ValueError("Empty/zero-byte dataset")
        if sum(sum(x[2]) for x in self.windows)!=self.raw_bytes:raise ValueError("Byte conservation failed")

    def batch(self,indices,device):
        rows=[self.windows[int(i)] for i in indices]
        # No cross-document attention: every row is one window of one document.
        x=torch.full((len(rows),self.seq_len),self.pad_id,dtype=torch.long)
        y=torch.full_like(x,-100);lengths=torch.zeros_like(x)
        for i,(a,b,c) in enumerate(rows):
            x[i,:len(a)]=torch.tensor(a);y[i,:len(b)]=torch.tensor(b);lengths[i,:len(c)]=torch.tensor(c)
        return x.to(device),y.to(device),lengths.to(device)

class BatchStream:
    def __init__(self,dataset,batch_size,seed):
        self.dataset=dataset;self.batch_size=batch_size
        self.generator=torch.Generator().manual_seed(seed)
        self.order=torch.randperm(len(dataset.windows),generator=self.generator).tolist();self.offset=0
    def next(self,device):
        ids=[]
        while len(ids)<self.batch_size:
            if self.offset==len(self.order):
                self.order=torch.randperm(len(self.dataset.windows),generator=self.generator).tolist();self.offset=0
            n=min(self.batch_size-len(ids),len(self.order)-self.offset)
            ids+=self.order[self.offset:self.offset+n];self.offset+=n
        return self.dataset.batch(ids,device)
    def state_dict(self):return dict(order=self.order,offset=self.offset,rng=self.generator.get_state())
    def load_state_dict(self,state):
        self.order=state["order"];self.offset=state["offset"];self.generator.set_state(state["rng"])
''',encoding='utf8')
(T/'harness/week2/config.py').write_text('''"""Extend the lead's inherited arm schema; never interpret null widths as defaults."""
from pathlib import Path
import copy
import yaml

PROFILES={"T1":(256,6,4,2,8,512,1024,245),"T2":(512,8,8,2,16,768,2048,1221),"T3":(640,10,10,2,16,896,2048,1221)}

def merge(a,b):
    out=copy.deepcopy(a)
    for k,v in b.items():out[k]=merge(out[k],v) if isinstance(v,dict) and isinstance(out.get(k),dict) else copy.deepcopy(v)
    return out

def load(path,seen=None):
    path=Path(path).resolve();seen=set() if seen is None else set(seen)
    if path in seen:raise ValueError("Config inheritance cycle")
    seen.add(path)
    obj=yaml.safe_load(path.read_text(encoding="utf8"))
    if not isinstance(obj,dict):raise ValueError("Config must be mapping")
    parent=obj.pop("inherit",None)
    return merge(load(path.parent/parent,seen),obj) if parent else obj

def validate(c):
    m=c["model"];r=c["run"];e=m["moe"];errors=[]
    for k in ["vocab_size","block_size","n_layer","n_head","n_kv_head","n_embd","expert_ffn_size"]:
        if isinstance(m.get(k),bool) or not isinstance(m.get(k),int) or m[k]<=0:errors.append("model."+k+" must be positive integer")
    if errors:return errors
    if m["n_embd"]%m["n_head"] or m["n_head"]%m["n_kv_head"]:errors.append("Invalid GQA geometry")
    if (m["n_embd"]//m["n_head"])%2:errors.append("RoPE needs even head dim")
    if not 1<=e["top_k"]<=e["num_experts"] or e["num_shared"]<0:errors.append("Invalid experts")
    if m.get("activation")!="swiglu" or m.get("position")!="rope":errors.append("Week2 requires SwiGLU and RoPE")
    if m.get("reversible",False):errors.append("Reversible backend not integrated")
    if m.get("ce_impl","torch")!="torch":errors.append("Only reference torch CE is implemented")
    if m.get("head_mode") not in ["projected_ke2_tied","untied_dense"]:errors.append("Explicit supported head_mode required")
    if r.get("batch_size",0)<=0 or r.get("micro_batch_size",0)<=0 or r["batch_size"]%r["micro_batch_size"]:errors.append("Batch must divide exactly into microbatches")
    if c["optim"]["name"]!="adamw":errors.append("Muon requires EXP-2 owner's integrated backend; not silently replaced")
    if c["optim"].get("schedule","constant")!="constant":errors.append("Only lead's constant schedule currently supported")
    if c["optim"].get("lr") is None or c["optim"]["lr"]<=0:errors.append("Explicit arm learning rate required")
    if r.get("dtype") not in ["fp32","bf16"]:errors.append("Only fp32/bf16 supported")
    return errors
''',encoding='utf8')
print('Created artifact/data/config integration modules')
