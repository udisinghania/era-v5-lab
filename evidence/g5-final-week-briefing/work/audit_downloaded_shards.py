"""Read-only verification of downloaded ZIP members; no dataset extraction or training."""
import collections
import hashlib
import io
import json
from pathlib import Path
import struct
import time
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DOWNLOADS = Path('C:/Users/udisi/Downloads')
TOKENIZER = DOWNLOADS / 'tokenizer_latest.json'

def sha(blob):
    return hashlib.sha256(blob).hexdigest()

def main():
    start = time.perf_counter()
    tokenizer_blob = TOKENIZER.read_bytes()
    tokenizer_sha = sha(tokenizer_blob)
    tok = json.loads(tokenizer_blob)
    vocab = max(list(tok['model']['vocab'].values()) + [t['id'] for t in tok['added_tokens']]) + 1
    special_mask = np.zeros(vocab, dtype=bool)
    special_mask[130725:] = True
    for token in tok['added_tokens']:
        if token.get('special'):
            special_mask[token['id']] = True
    reports = []
    with zipfile.ZipFile(DOWNLOADS/'sample_v0_shards_all.zip') as full, \
         zipfile.ZipFile(DOWNLOADS/'sample_v0_shards_idx_only.zip') as small:
        by_name = {Path(i.filename).name: i for i in full.infolist() if not i.is_dir()}
        small_names = {Path(i.filename).name: i for i in small.infolist() if not i.is_dir()}
        manifests = []
        for name, info in by_name.items():
            if name.endswith('.json'):
                m = json.loads(full.read(info))
                if m.get('schema_version') == 'shard-v1':
                    manifests.append((name, m))
        for name, m in sorted(manifests):
            sid = m['shard_id']
            index_blob = full.read(by_name[sid+'.idx.npy'])
            index = np.load(io.BytesIO(index_blob), allow_pickle=False)
            checks = {
                'tokenizer_hash': m['tokenizer_sha256'] == tokenizer_sha,
                'index_hash': sha(index_blob) == m['index_sha256'],
                'index_dtype_shape': index.dtype == np.int64 and index.ndim == 1 and len(index) == m['doc_count']+1,
                'index_offsets': int(index[0]) == 0 and int(index[-1]) == m['token_count'] and bool(np.all(np.diff(index)>0)),
                'idx_only_identical': small.read(small_names[sid+'.idx.npy']) == index_blob,
                'idx_manifest_identical': json.loads(small.read(small_names[name])) == m,
            }
            for suffix, key in [('.docs.parquet','sample_metadata_sha256'),('.quality_report.json','quality_report_sha256')]:
                checks[key] = sha(full.read(by_name[sid+suffix])) == m[key]
            info = by_name[sid+'.bin']
            digest = hashlib.sha256()
            offset = 0
            eos_count = 0
            bad_end = 0
            forbidden_inside = 0
            bad_vocab = 0
            first_bos = 0
            ends = index[1:] - 1
            starts = index[:-1]
            with full.open(info) as stream:
                header = stream.read(1024)
                digest.update(header)
                magic, version, count = struct.unpack('<iii', header[:12])
                checks['header_and_size'] = (magic == 20261025 and version == 2 and count == m['token_count']
                    and info.file_size == m['payload_bytes'] == 1024+4*count)
                while True:
                    chunk = stream.read(16*1024*1024)
                    if not chunk:
                        break
                    digest.update(chunk)
                    ids = np.frombuffer(chunk,dtype='<u4')
                    stop = offset+len(ids)
                    bad_vocab += int(np.count_nonzero(ids >= vocab))
                    safe_ids = np.minimum(ids,vocab-1)
                    specials = special_mask[safe_ids]
                    lo,hi = np.searchsorted(ends,[offset,stop])
                    end_positions = ends[lo:hi]-offset
                    bad_end += int(np.count_nonzero(ids[end_positions] != m['eos_token_id']))
                    forbidden_inside += int(specials.sum()) - int(specials[end_positions].sum())
                    eos_count += int(np.count_nonzero(ids == m['eos_token_id']))
                    lo,hi = np.searchsorted(starts,[offset,stop])
                    first_bos += int(np.count_nonzero(ids[starts[lo:hi]-offset] == 130725))
                    offset = stop
            checks.update(payload_sha256=digest.hexdigest()==m['payload_sha256'],
                token_count=offset==m['token_count'],all_documents_end_eos=bad_end==0,
                no_interior_special_tokens=forbidden_inside==0,all_ids_in_vocab=bad_vocab==0,
                exactly_one_eos_per_document=eos_count==m['doc_count'],no_bos_in_shards=first_bos==0)
            lengths = np.diff(index)-1
            windows = {str(L):int(np.sum((lengths+L-1)//L)) for L in [2048,4096]}
            reports.append(dict(shard_id=sid,status='PASS' if all(checks.values()) else 'FAIL',checks=checks,
                documents=m['doc_count'],tokens_including_eos=m['token_count'],
                content_tokens=m['token_count']-m['doc_count'],windows=windows,pack_id=m['pack_id'],domain=m['domain'],
                language=m['language'],payload_sha256=m['payload_sha256'],index_sha256=m['index_sha256'],
                decontam_set_sha256=m.get('decontam_set_sha256'),split=m['split']))
        pipeline = json.loads(full.read(by_name['cleaning_pipeline.json']))
        summary = dict(status='PASS' if all(r['status']=='PASS' for r in reports) else 'FAIL',
            scope='Full token payload/index/sidecar hashes, token bounds and document-boundary verification; not a fresh decontamination scan',
            command='python work/audit_downloaded_shards.py',tokenizer_sha256=tokenizer_sha,
            archives=[str(DOWNLOADS/'sample_v0_shards_all.zip'),str(DOWNLOADS/'sample_v0_shards_idx_only.zip')],
            shards=len(reports),documents=sum(r['documents'] for r in reports),
            tokens_including_eos=sum(r['tokens_including_eos'] for r in reports),
            content_tokens=sum(r['content_tokens'] for r in reports),
            recorded_decontam_sets=sorted(set(r['decontam_set_sha256'] for r in reports)),
            domains=dict(collections.Counter(r['domain'] for r in reports)),
            cleaning_pipeline=pipeline,elapsed_seconds=round(time.perf_counter()-start,3),
            limitations=['Parquet hashes verified; Parquet document IDs/count columns not parsed.',
                'Manifest decontam_set_sha256 is provenance, not fresh full-scan zero-match evidence.',
                'Exact dry-run-2 payload-list identity requires comparison with its pinned data declaration.',
                'BOS/EOS training contract and mixture shares remain to be frozen.'],results=reports)
    out=ROOT/'outputs'/'downloaded-shards-audit.json'
    out.write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in summary.items() if k!='results'},indent=2),flush=True)

if __name__ == '__main__':
    main()
