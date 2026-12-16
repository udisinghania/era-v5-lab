"""Export the frozen G5 window pool as shard-v1 without retokenizing or changing documents."""
import argparse,hashlib,itertools,json,time,shutil
from pathlib import Path
import numpy as np

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def dump(path,value):
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2),encoding='utf8');tmp.replace(path)
def export(pool,out,*,byte_table,max_documents_per_shard=None):
 started=time.monotonic();pool=Path(pool).resolve();out=Path(out).resolve()
 if out.exists():raise ValueError('Use a fresh export directory')
 declaration=json.loads((pool/'train.shard-windows.json').read_text());meta_path=pool/declaration['cache_directory']/'metadata.json'
 if sha(meta_path)!=declaration['metadata_sha256']:raise ValueError('Pool metadata hash differs')
 meta=json.loads(meta_path.read_text());token_path=meta_path.parent/'tokens.bin';ledger=pool/declaration['documents']['path']
 if sha(token_path)!=meta['files']['tokens.bin']['sha256'] or sha(ledger)!=declaration['documents']['sha256']:raise ValueError('Pool tokens or ledger hash differs')
 if max_documents_per_shard is not None and (type(max_documents_per_shard) is not int or max_documents_per_shard<1):raise ValueError('Invalid sample bound')
 docs=[json.loads(line) for line in ledger.read_text(encoding='utf8').splitlines()];tokens=np.memmap(token_path,mode='r',dtype='<u4')
 if sum(d['content_tokens']+1 for d in docs)!=len(tokens):raise ValueError('Document ledger does not cover the token pool')
 if sha(byte_table)!=meta['identity']['artifacts']['table_file_sha256']:raise ValueError('Byte table differs from frozen pool')
 clearance=pool/'train-v2-clearance.json'
 if json.loads(clearance.read_text())['input_sha256']!=sha(pool/'train.shard-windows.json'):raise ValueError('Original clearance does not bind the pool')
 origin={s['shard_id']:s for s in declaration['source_shards']};out.mkdir();shards=out/'shards';shards.mkdir();offset=0;seen=set();receipts=[];lanes={}
 shutil.copyfile(byte_table,out/'byte-table.npz');shutil.copyfile(clearance,out/'source-clearance.json')
 for sid,items in itertools.groupby(docs,key=lambda d:d['shard_id']):
  if sid in seen:raise ValueError('Source documents are not grouped by shard')
  seen.add(sid);items=list(items);selected=items if max_documents_per_shard is None else items[:max_documents_per_shard]
  lengths=np.array([d['content_tokens']+1 for d in selected],dtype='<i8');idx=np.r_[np.int64(0),lengths.cumsum()].astype('<i8');count=int(idx[-1])
  if count>=2**31:raise ValueError('Shard header token count overflow')
  if not bool(np.all(tokens[offset+idx[1:]-1]==declaration['eos_id'])):raise ValueError('Document EOS differs')
  name='g5-subset-'+sid;payload=shards/(name+'.bin');index=shards/(name+'.idx.npy');header=np.zeros(256,dtype='<i4');header[:3]=[20261025,2,count]
  with payload.open('wb') as f:
   header.tofile(f)
   for n in range(0,count,4*1024*1024):tokens[offset+n:offset+min(count,n+4*1024*1024)].tofile(f)
  np.save(index,idx,allow_pickle=False)
  # Preserve known lane information; original language metadata is unavailable in this pool.
  lane=origin[sid]['domain'];pack=name.rsplit('-train-',1)[0]
  manifest=dict(schema_version='shard-v1',shard_id=name,pack_id=pack,capability_lane=lane,language='und',split='train',tokenizer_sha256=meta['identity']['artifacts']['tokenizer_sha256'],eos_token_id=declaration['eos_id'],token_dtype='uint32',token_count=count,doc_count=len(selected),payload_bytes=payload.stat().st_size,payload_uri=payload.name,index_uri=index.name,payload_sha256=sha(payload),index_sha256=sha(index),derived_from=dict(source_shard_id=sid,source_payload_sha256=origin[sid]['payload_sha256'],pool_declaration_sha256=sha(pool/'train.shard-windows.json'),ledger_sha256=declaration['documents']['sha256'],first_pool_token=offset,document_hashes=[d['sha256'] for d in selected],token_ids_unchanged=True))
  dump(shards/(name+'.json'),manifest);receipts.append({k:manifest[k] for k in ['shard_id','token_count','doc_count','payload_sha256','index_sha256']});lanes[lane]=lanes.get(lane,0)+count
  check=np.memmap(payload,mode='r',dtype='<u4',offset=1024,shape=(count,));assert np.array_equal(check,tokens[offset:offset+count]);del check
  offset+=sum(d['content_tokens']+1 for d in items)
 assert offset==len(tokens) and seen==set(origin)
 for seed in [1234,1235]:
  config=dict(seed=seed,byte_table='byte-table.npz',shards=dict(roots=['shards'],split='train',verify='full',missing='error',tokenizer_sha256=meta['identity']['artifacts']['tokenizer_sha256'],eos_id=declaration['eos_id'],bos_id=meta['identity']['artifacts']['bos_id'],pad_id=meta['identity']['artifacts']['pad_id']),stages=[dict(from_batch=0,seq_len=2048,rows=2)],weights=dict(lanes=lanes,always_on=[]),packing=dict(pool=16,always_on=dict(min_windows=64,max_windows=256,span_batches=[2,8],max_wait_batches=2)),runtime=dict(snapshot_every=64,max_open_shards=256,resume_check_batches=2,index_cache_dir=None),caps=dict(max_source_passes=3,max_dataset_epochs=4))
  dump(out/f'mixture-s{seed}.json',config)
 report=dict(status='EXPORTED_TOKEN_IDENTITY_VERIFIED',sample=max_documents_per_shard is not None,original_pool_targets=len(tokens),exported_targets=sum(r['token_count'] for r in receipts),exported_documents=sum(r['doc_count'] for r in receipts),shards=receipts,domain_targets=lanes,elapsed_seconds=time.monotonic()-started,source_declaration_sha256=sha(pool/'train.shard-windows.json'),tokenization='None: existing IDs copied verbatim, documents and EOS preserved',decontamination='No new scan; inherited clearance must be bound by a separate receipt before training',mixture='Original pool domain proportions, not production weights or an8%Indic claim',language='und because original per-language metadata is not present; no per-language share claim',ready_for_training=False,remaining=['Linux real-loader piece, packing and resume checks','Freeze new loader state and matched budgets for all arms; original window-stream state is not directly reusable'])
 report['byte_table_sha256']=sha(out/'byte-table.npz');report['source_clearance_sha256']=sha(clearance)
 dump(out/'export-receipt.json',report);return report

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--pool',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--byte-table',type=Path,required=True);p.add_argument('--max-documents-per-shard',type=int);a=p.parse_args();r=export(a.pool,a.out,byte_table=a.byte_table,max_documents_per_shard=a.max_documents_per_shard);print(json.dumps({k:r[k] for k in ['status','sample','exported_targets','exported_documents','elapsed_seconds']}))
if __name__=='__main__':main()
