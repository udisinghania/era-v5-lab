"""Retokenize the existing pilot text with exact tokenizer v0; never resplit/reclean."""
from pathlib import Path
import argparse
import collections
import gzip
import hashlib
import json
import shutil
import time
import numpy as np
from week2.artifacts import Artifacts,sha256

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--tokenizer",type=Path,required=True)
    p.add_argument("--byte-table",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):p.error("Use an empty output directory")
    original=json.loads((a.source/"manifest.json").read_text(encoding="utf8"))
    artifacts=Artifacts(a.tokenizer,a.byte_table)
    eos=artifacts.tokenizer.token_to_id("<|end_of_text|>")
    if eos is None:raise ValueError("Missing actual EOS token")
    for split in ["train","validation"]:
        src=a.source/(split+".jsonl.gz")
        if sha256(src)!=original["files"][src.name]["sha256"]:raise ValueError("Source hash mismatch: "+str(src))
    a.out.mkdir(parents=True,exist_ok=True)
    summary={};sets={};groups={};files={};started=time.perf_counter()
    for split in ["train","validation"]:
        seen=set();ids_seen=set();group_seen=set();tokens=stored=raw_bytes=docs=changed=0
        mixture={k:collections.defaultdict(lambda:{"documents":0,"content_tokens":0,"utf8_bytes":0}) for k in ["domain","language","source_id","license_id"]}
        path=a.out/(split+".jsonl");binary=a.out/(split+".tokens.uint32.bin")
        with gzip.open(a.source/(split+".jsonl.gz"),"rt",encoding="utf8",errors="strict") as source, path.open("w",encoding="utf8",newline="\n") as out,binary.open("wb") as bins:
            for line in source:
                record=json.loads(line);text=record["text"]
                raw=text.encode("utf8");digest=hashlib.sha256(raw).hexdigest()
                if digest!=record["content_sha256"]:raise ValueError("Original text hash mismatch")
                if digest in seen:raise ValueError("Duplicate source text within split")
                seen.add(digest);identity=record["record_id"]
                if identity in ids_seen:raise ValueError("Duplicate source document id")
                ids_seen.add(identity);group_seen.add(record["group_id"])
                ids=artifacts.encode(text)  # Every record checks exact raw-byte reconstruction.
                if not ids:raise ValueError("Empty tokenization")
                changed+=int(len(ids)!=record["content_tokens"])
                record.update(id=identity,token_offset=stored,content_tokens=len(ids),stored_tokens=len(ids)+1)
                # No normalization, resampling, head-specific transform or BOS insertion.
                out.write(json.dumps(record,ensure_ascii=False,separators=(",",":"))+"\n")
                bins.write(np.asarray(ids+[eos],dtype="<u4").tobytes())
                docs+=1;tokens+=len(ids);stored+=len(ids)+1;raw_bytes+=len(raw)
                for key in mixture:
                    value=mixture[key][record[key]];value["documents"]+=1;value["content_tokens"]+=len(ids);value["utf8_bytes"]+=len(raw)
                if docs%25000==0:print(f"{split}: {docs} documents; {tokens} content tokens",flush=True)
        if docs!=original["totals"][split]["documents"]:raise ValueError("Document count changed")
        sets[split]=seen;groups[split]=group_seen
        summary[split]={"documents":docs,"content_tokens":tokens,"stored_tokens":stored,"utf8_text_bytes":raw_bytes,"documents_with_changed_token_count":changed,"mixture":{k:dict(v) for k,v in mixture.items()}}
        for f in [path,binary]:files[f.name]={"bytes":f.stat().st_size,"sha256":sha256(f)}
        print(f"{split} done: {docs} docs, {tokens} tokens",flush=True)
    if sets["train"]&sets["validation"]:raise ValueError("Cross-split exact text overlap")
    if groups["train"]&groups["validation"]:raise ValueError("Cross-split source group overlap")
    assets=a.out/"artifacts";assets.mkdir()
    shutil.copy2(a.tokenizer,assets/"tokenizer_v0.json");shutil.copy2(a.byte_table,assets/"raw_table_v0_P32.npz")
    for f in assets.iterdir():files[str(f.relative_to(a.out)).replace("\\","/")]={"bytes":f.stat().st_size,"sha256":sha256(f)}
    manifest={"status":"REAL_DATA_V0_RETOKENIZED_ENGINEERING_CANDIDATE","tokenizer":artifacts.identity(),"eos_token_id":eos,"token_storage":"little-endian uint32; one structural EOS appended per document; NOT part of text BPB denominator","source_manifest_sha256":sha256(a.source/"manifest.json"),"source_tokenizer_sha256":original["tokenizer_sha256"],"splits":summary,"files":files,"checks":{"all_text_hashes_preserved":True,"all_documents_exact_byte_roundtrip":True,"exact_train_validation_overlap":0,"source_group_overlap":0},"g9_full_fingerprint_check":"NOT_RUN; old proxy check is not full clearance","official_week2_holdout":"NOT_THIS_DATASET; person2 supplies approved holdout","weight_tying":"Model choice; identical dataset usable with tied or untied heads","source_limitations":original.get("limitations",[]),"wall_seconds":time.perf_counter()-started}
    (a.out/"manifest.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding="utf8")
    print(json.dumps({k:{j:v for j,v in s.items() if j!="mixture"} for k,s in summary.items()},indent=2),flush=True)

if __name__=="__main__":main()
