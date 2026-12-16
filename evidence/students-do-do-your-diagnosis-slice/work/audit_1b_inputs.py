import json,gzip,collections,pathlib,hashlib
from tokenizers import Tokenizer
root=pathlib.Path(r'C:\Users\udisi\Documents\Codex\2026-09-19\wat\outputs\Corpus_20M_v1')
tp=pathlib.Path(r'D:\github_repos\BrahmicTokenizer-131K\tokenizer.json')
tok=Tokenizer.from_file(str(tp)); artifact=json.loads(tp.read_text(encoding='utf-8'))
files=sorted((root/'baseline/data/frozen_corpus_v1').rglob('*.jsonl.gz'))+sorted((root/'additions').rglob('documents.jsonl.gz'))
summary=[]
for p in files:
 counts=collections.Counter();licenses=collections.Counter();languages=collections.Counter();sample=[];chars=0;docs=0
 with gzip.open(p,'rt',encoding='utf-8') as f:
  for line in f:
   x=json.loads(line);text=x.get('text');
   if not isinstance(text,str):continue
   docs+=1;chars+=len(text);counts[str(x.get('permission','unknown'))]+=1;licenses[str(x.get('license_id','unknown'))]+=1;languages[str(x.get('language','unknown'))]+=1
   if len(sample)<200:sample.append(text)
 nt=sum(len(e.ids) for e in tok.encode_batch(sample,add_special_tokens=False)) if sample else 0
 sc=sum(map(len,sample));estimate=round(chars*nt/sc) if sc else 0
 summary.append(dict(path=str(p),documents=docs,characters=chars,permissions=dict(counts),licenses=dict(licenses),languages=dict(languages),sample_documents=len(sample),sample_characters=sc,sample_brahmic_tokens=nt,estimated_brahmic_tokens=estimate,estimate_note='First 200 documents per file, not random; rough sizing only, not a completed retokenization'))
bs=list(range(ord('!'),ord('~')+1))+list(range(161,173))+list(range(174,256));cs=bs[:];n=0
for b in range(256):
 if b not in bs:bs.append(b);cs.append(256+n);n+=1
inv={chr(c):b for b,c in zip(bs,cs)};special={x['id'] for x in artifact['added_tokens'] if x['special']}
mismatch=0;normal=0;over32=0;bad=0;specialover=0
for piece,i in artifact['model']['vocab'].items():
 if i in special:
  specialover+=len(piece.encode())>32;continue
 try:raw=bytes(inv[c] for c in piece)
 except KeyError:bad+=1;continue
 normal+=1;over32+=len(raw)>32
 mismatch+=raw!=tok.decode([i],skip_special_tokens=False).encode('utf-8')
report=dict(status='READ_ONLY_AUDIT_NO_TRAINING_NO_DATASET_BUILD',tokenizer_sha256=hashlib.sha256(tp.read_bytes()).hexdigest(),raw_files=summary,byte_mapping_check=dict(normal_tokens=normal,raw_byte_tokens_over32=over32,raw_bytes_differ_from_single_token_decode_utf8=mismatch,unmapped_tokens=bad,special_tokens_over32=specialover),total_raw_documents=sum(x['documents'] for x in summary),estimated_all_split_brahmic_tokens=sum(x['estimated_brahmic_tokens'] for x in summary))
out=pathlib.Path('outputs/team5-1b-assessment/dataset_audit.json');out.write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in report.items() if k!='raw_files'},indent=2))
print('TRAIN ESTIMATE',sum(x['estimated_brahmic_tokens'] for x in summary if set(x['permissions'])=={'train'}))
print('raw source totals',[(pathlib.Path(x['path']).parent.name,pathlib.Path(x['path']).name,x['documents'],x['estimated_brahmic_tokens']) for x in summary])
