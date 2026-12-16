"""Check small Parquet/index members; reuse completed token-payload audit."""
import hashlib
import io
import json
from pathlib import Path
import zipfile
import numpy as np
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[1]
audit_path=ROOT/'outputs/downloaded-shards-audit.json'
audit=json.loads(audit_path.read_text(encoding='utf8'))
checks=[]
all_ids=set()
duplicate_ids_across_shards=0
with zipfile.ZipFile(Path(audit['archives'][0])) as z:
    names={Path(i.filename).name:i for i in z.infolist() if not i.is_dir()}
    for r in audit['results']:
        sid=r['shard_id']
        manifest=json.loads(z.read(names[sid+'.json']))
        blob=z.read(names[sid+'.docs.parquet'])
        assert hashlib.sha256(blob).hexdigest()==manifest['sample_metadata_sha256']
        idx=np.load(io.BytesIO(z.read(names[sid+'.idx.npy'])),allow_pickle=False)
        table=pq.read_table(io.BytesIO(blob))
        ids=table.column('doc_id').to_pylist()
        lengths=np.array(table.column('n_tokens').to_pylist(),dtype=np.int64)
        ok=(len(ids)==r['documents'] and all(x is not None and str(x) for x in ids)
            and len(set(ids))==len(ids) and np.array_equal(lengths,np.diff(idx)))
        duplicate_ids_across_shards+=len(set(ids)&all_ids)
        all_ids.update(ids)
        checks.append(dict(shard_id=sid,status='PASS' if ok else 'FAIL',columns=table.column_names,documents=len(ids)))
out=dict(status='PASS' if all(c['status']=='PASS' for c in checks) else 'FAIL',
    command='python work/check_shard_metadata.py',payload_audit_sha256=hashlib.sha256(audit_path.read_bytes()).hexdigest(),
    shards=len(checks),documents=sum(c['documents'] for c in checks),
    unique_doc_ids_across_shards=len(all_ids),duplicate_doc_ids_across_shards=duplicate_ids_across_shards,
    scope='Parquet hashes, per-shard unique/nonempty IDs, row counts, and all n_tokens versus index offsets; not content deduplication.',results=checks)
(ROOT/'outputs/shard-metadata-audit.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
print(json.dumps({k:v for k,v in out.items() if k!='results'},indent=2))
