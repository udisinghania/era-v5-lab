import argparse, hashlib, json, re
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

def digest(path):
    with path.open("rb") as file:
        hasher = hashlib.sha256()
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            hasher.update(chunk)
        return hasher.hexdigest()

def audit(root, template, shard, tokenizer, vocab_size, eos):
    manifest = root / f"{shard}.json"
    m = json.loads(manifest.read_bytes())
    checks = []
    def check(name, expected, observed):
        checks.append((name, expected, observed, expected == observed))
    def j(name):
        return json.loads((root / name).read_bytes())
    check("Manifest keys", sorted(template), sorted(m))
    check("Malformed SHA-256 fields", [], [k for k in template if k.endswith("_sha256") and not re.fullmatch("[0-9a-f]{64}", str(m.get(k)))])
    for k, value in dict(schema_version="shard-v1", dataset_version="sample", shard_id=shard,
            pack_id=shard.rsplit("-",2)[0], format="brahmic_u32_v2+doc_index", token_dtype="uint32",
            split="train", eos_token_id=eos, tokenizer_sha256=tokenizer).items():
        check(k, value, m[k])
    lang, script, domain, lane = ("java", "Latn", "code", "code") if shard.startswith("code-java") else ("te", "Telu", "indic", "general_language")
    for k, value in zip(("language", "script", "domain", "capability_lane"), (lang, script, domain, lane)):
        check(k, value, m[k])
    check("Writer commit format", True, bool(re.fullmatch("[0-9a-f]{40}",m["created_by"])))
    for name, field in [("payload","bin"),("index","idx.npy"),("sample_metadata","docs.parquet"),("quality_report","quality_report.json")]:
        filename = f"{shard}.{field}"
        check(f"{name} filename", filename, Path(m[f"{name}_uri"]).name)
        check(f"{name} SHA-256", m[f"{name}_sha256"], digest(root / filename))
    check("Cleaning pipeline SHA-256", m["cleaning_pipeline_sha256"], digest(root/"cleaning_pipeline.json"))
    pipeline = j("cleaning_pipeline.json")
    check("Pipeline fields", ["clean_py_sha256","dedup","f2_set_sha256"], sorted(pipeline))
    check("Pipeline clean.py SHA-256 format", True, bool(re.fullmatch("[0-9a-f]{64}",pipeline["clean_py_sha256"])))
    check("Pipeline F2 SHA-256", m["decontam_set_sha256"], pipeline["f2_set_sha256"])
    check("Pipeline dedup version recorded", True, pipeline["dedup"] is not None)
    payload = root/f"{shard}.bin"
    check("Payload bytes", m["payload_bytes"], payload.stat().st_size)
    check("Header + token byte arithmetic", 1024+4*m["token_count"], payload.stat().st_size)
    header = np.fromfile(payload, dtype="<i4", count=256)
    check("Header magic/version/count", [20261025,2,m["token_count"]], header[:3].tolist())
    check("Header length and reserved fields", True, len(header)==256 and not bool(header[3:].any()))
    tokens = np.memmap(payload,mode="r",dtype="<u4",offset=1024)
    check("Actual payload token count", m["token_count"], int(tokens.size))
    check("Vocabulary bounds", True, int(tokens.max()) < vocab_size)
    index=np.load(root/f"{shard}.idx.npy",allow_pickle=False)
    check("Index dtype", "int64", str(index.dtype))
    check("Index shape", [m["doc_count"]+1], list(index.shape))
    check("Index endpoints", [0,int(tokens.size)], [int(index[0]),int(index[-1])])
    check("Index strictly increasing", True, bool((np.diff(index)>0).all()))
    check("EOS at every indexed document end", m["doc_count"], int((tokens[index[1:]-1]==eos).sum()))
    check("Total EOS occurrences", m["doc_count"], int(np.count_nonzero(tokens==eos)))
    parquet=pq.ParquetFile(root/f"{shard}.docs.parquet")
    check("Parquet row count", m["doc_count"], parquet.metadata.num_rows)
    check("Parquet metadata-only schema", sorted(["doc_id","input_part","input_row","n_tokens","n_chars","lang_label"]), sorted(parquet.schema_arrow.names))
    rows=parquet.read(columns=["n_tokens"]).column(0).to_numpy()
    check("Parquet n_tokens vs indexed spans (including EOS)", True, bool(np.array_equal(rows,np.diff(index))))
    quality=j(f"{shard}.quality_report.json")
    check("Quality shard identity", shard, quality["shard_id"])
    check("Quality docs in shard", m["doc_count"], quality["docs_in_shard"])
    reasons=["empty","roundtrip","secret","special"]
    check("Quality omission buckets", reasons, sorted(quality["left_out"]))
    check("Quality omission list buckets", reasons, sorted(quality["left_out_docs"]))
    for reason in reasons:
        check(f"Reported {reason} omission count vs ID list", quality["left_out"][reason], len(quality["left_out_docs"][reason]))
    check("Quality rows read accounting", m["doc_count"]+sum(quality["left_out"].values()), quality["rows_read"])
    return dict(checks=checks, manifest_sha256=digest(manifest), bin_bytes=payload.stat().st_size,
                vocabulary_min=int(tokens.min()), vocabulary_max=int(tokens.max()), omissions=quality["left_out"],
                artifact_bytes={f.suffix if not f.name.endswith(("idx.npy","docs.parquet","quality_report.json")) else f.name[len(shard)+1:]: f.stat().st_size for f in root.glob(f"{shard}.*")})

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("template",type=Path)
    p.add_argument("tokenizer",type=Path)
    args=p.parse_args()
    template=json.loads(args.template.read_bytes())
    tokenizer="e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"
    if digest(args.tokenizer) != tokenizer:
        raise ValueError("Frozen tokenizer hash mismatch")
    loaded = Tokenizer.from_file(str(args.tokenizer))
    vocab_size, eos = loaded.get_vocab_size(), loaded.token_to_id("<|endoftext|>")
    if (vocab_size, eos) != (131072, 130822):
        raise ValueError("Unexpected frozen tokenizer vocabulary or EOS")
    shards=("code-java-train-000000","ind-te-sangraha-v-train-000000")
    print(json.dumps({s:audit(args.root,template,s,tokenizer,vocab_size,eos) for s in shards},indent=2))

