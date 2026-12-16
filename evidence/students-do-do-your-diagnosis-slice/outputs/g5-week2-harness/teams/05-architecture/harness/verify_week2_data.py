"""Independent all-record structure/bytes and seeded tokenization-sample verifier."""
from pathlib import Path
import argparse
import gzip
import json
import itertools
import numpy as np
from week2.artifacts import Artifacts,sha256

def main():
    p=argparse.ArgumentParser();p.add_argument("dataset",type=Path);p.add_argument("--source",type=Path,required=True);a=p.parse_args()
    m=json.loads((a.dataset/"manifest.json").read_text(encoding="utf8"))
    for name,info in m["files"].items():
        f=a.dataset/name
        if f.stat().st_size!=info["bytes"] or sha256(f)!=info["sha256"]:raise ValueError("Output file integrity failed: "+name)
    art=Artifacts(a.dataset/"artifacts/tokenizer_v0.json",a.dataset/"artifacts/raw_table_v0_P32.npz")
    reports={}
    for split in ["train","validation"]:
        expected=m["splits"][split];data=np.memmap(a.dataset/(split+".tokens.uint32.bin"),dtype="<u4",mode="r")
        if len(data)!=expected["stored_tokens"] or int(data.max())>=len(art.lengths):raise ValueError("Token count/range mismatch")
        sample=set(np.random.default_rng(1234).choice(expected["documents"],min(256,expected["documents"]),replace=False).tolist())
        offset=bytes_total=tokens=docs=sampled=0
        with (a.dataset/(split+".jsonl")).open(encoding="utf8") as f,gzip.open(a.source/(split+".jsonl.gz"),"rt",encoding="utf8") as old:
            for index,(line,original_line) in enumerate(itertools.zip_longest(f,old)):
                if line is None or original_line is None:raise ValueError("Source/output record count differs")
                record=json.loads(line);original=json.loads(original_line)
                for key,value in original.items():
                    if key not in ["content_tokens","stored_tokens","token_offset"] and record[key]!=value:raise ValueError("Source metadata/text changed: "+key)
                if record["id"]!=original["record_id"]:raise ValueError("Document identity changed")
                n=record["content_tokens"]
                if record["token_offset"]!=offset or record["stored_tokens"]!=n+1 or int(data[offset+n])!=m["eos_token_id"]:raise ValueError("Document boundary/index mismatch")
                nbytes=len(record["text"].encode("utf8"))
                if int(art.lengths[data[offset:offset+n]].sum())!=nbytes:raise ValueError("Token/UTF8-byte conservation failed")
                if index in sample:
                    ids=art.encode(record["text"])
                    if not np.array_equal(data[offset:offset+n],np.asarray(ids,dtype="<u4")):raise ValueError("Independent sampled retokenization mismatch")
                    sampled+=1
                bytes_total+=nbytes;tokens+=n;offset+=n+1;docs+=1
        if (docs,tokens,offset,bytes_total)!=(expected["documents"],expected["content_tokens"],expected["stored_tokens"],expected["utf8_text_bytes"]):raise ValueError("Manifest totals mismatch")
        reports[split]={"documents":docs,"content_tokens":tokens,"stored_tokens":offset,"utf8_text_bytes":bytes_total,"independently_retokenized_samples":sampled,"all_source_text_and_metadata_preserved":True,"all_document_offsets_eos_and_byte_counts_verified":True}
        print(split+" verification passed",flush=True)
    result={"status":"PASS","splits":reports,"all_file_hashes_match":True,"g9_full_check":"NOT_RUN","model_training_started":False}
    (a.dataset/"verification.json").write_text(json.dumps(result,indent=2),encoding="utf8");print(json.dumps(result,indent=2))

if __name__=="__main__":main()
