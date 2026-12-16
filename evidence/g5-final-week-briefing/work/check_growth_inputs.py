import collections
import hashlib
import json
from pathlib import Path
import sys

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r"D:\github_repos\era-v5-lab\teams\05-architecture\harness")
from week2.artifacts import Artifacts, P1536_SHA256, sha256

root = Path(r"C:\Users\udisi\Documents\Codex\2026-10-24\students-do-do-your-diagnosis-slice\outputs")
data = root / "team5-pilot-tokenizer-v0-2026-11-01"
tokenizer = Path(r"C:\Users\udisi\Downloads\tokenizer_latest.json")
table = root / "g5-week3-p1536/tables/raw_table_P32.npz"
artifacts = Artifacts(tokenizer, table, expected_tokenizer_sha=P1536_SHA256)
manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
report = {
    "tokenizer_path": str(tokenizer),
    "table_path": str(table),
    "lab_artifact_validation": "PASS: full vocabulary raw-byte comparison and content hash",
    "identity": artifacts.identity(),
    "data_directory": str(data),
    "historical_tokenizer_sha256": manifest["tokenizer"]["tokenizer_sha256"],
    "cached_token_ids_reusable_with_new_tokenizer": False,
    "dataset_manifest_sha256": sha256(data / "manifest.json"),
    "historical_checks": manifest["checks"],
    "benchmark_overlap_status": manifest["g9_full_fingerprint_check"],
    "official_holdout_status": manifest["official_week2_holdout"],
    "splits": {},
}
for split in ("train", "validation"):
    path = data / f"{split}.jsonl"
    file_sha = sha256(path)
    assert file_sha == manifest["files"][path.name]["sha256"]
    sample_docs = original_bytes = new_tokens = changed_counts = 0
    languages = collections.Counter()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            text = row["text"]
            raw = text.encode("utf-8")
            assert hashlib.sha256(raw).hexdigest() == row["content_sha256"]
            ids = artifacts.encode(text)
            sample_docs += 1
            original_bytes += len(raw)
            new_tokens += len(ids)
            changed_counts += len(ids) != row["content_tokens"]
            languages[row["language"]] += 1
            if sample_docs == 1000:
                break
    historical = manifest["splits"][split]
    report["splits"][split] = {
        "path": str(path), "file_sha256": file_sha,
        "file_matches_manifest": True,
        "historical_documents": historical["documents"],
        "historical_content_tokens": historical["content_tokens"],
        "historical_original_utf8_bytes": historical["utf8_text_bytes"],
        "sample_type": "first 1000 documents; not a representative mixture sample",
        "sample_documents": sample_docs,
        "sample_original_utf8_bytes": original_bytes,
        "sample_p1536_content_tokens": new_tokens,
        "sample_documents_with_changed_token_count": changed_counts,
        "sample_languages": dict(languages),
        "sample_encode_and_normalized_byte_reconstruction": "PASS",
    }
report["limitations"] = [
    "Full dataset has not been retokenized or recounted with p1536.",
    "Sample encoding does not certify all records or benchmark cleanliness.",
    "Historical split-overlap checks were read from the manifest, not rerun.",
    "No training, lab-code modification, or source-data modification performed.",
]
destination = Path(__file__).resolve().parents[1] / "outputs/growth-input-validation.json"
destination.parent.mkdir(parents=True, exist_ok=True)
destination.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(report, indent=2, ensure_ascii=False))
