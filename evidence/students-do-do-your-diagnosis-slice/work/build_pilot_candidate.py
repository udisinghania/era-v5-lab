"""Build a local research-pilot candidate only. Never trains or changes source files."""
import array,collections,gzip,hashlib,json,pathlib,random,re,sys,unicodedata
import pyarrow.parquet as pq
from tokenizers import Tokenizer
OUT=pathlib.Path('outputs/team5-pilot-data-v0')
OLD=pathlib.Path(r'C:\Users\udisi\Documents\Codex\2026-09-19\wat\outputs\Corpus_20M_v1')
W4=pathlib.Path(r'D:\ERAv5\Week_4\twm_pilot_500k_v1')
TP=pathlib.Path(r'D:\github_repos\BrahmicTokenizer-131K\tokenizer.json')
LANGS=['as','bn','gu','kn','ml','mr','or','pa','ta','te']
TOK=Tokenizer.from_file(str(TP));EOS=36
TAG=re.compile(r'\[(AS|BN|GU|HI|KN|ML|MR|OR|PA|TA|TE)\] ')
WRAP=re.compile(r'<state> (.*?) </state> <action> translate_multiplex </action> <observation> (.*?) </observation>',re.S)
WORD=re.compile(r'\w+',re.UNICODE)

def norm(t):return unicodedata.normalize('NFC',t).strip()
def digest(t):return hashlib.sha256(norm(t).encode()).hexdigest()
def words(t):return WORD.findall(norm(t).casefold())
def grams(t):
 w=words(t)
 return (' '.join(w[i:i+13]) for i in range(len(w)-12))
def unpack(row):
 m=WRAP.fullmatch(row['twm'])
 if not m:raise ValueError('Unexpected TWM format; cannot safely extract translations')
 obs=m[2];matches=list(TAG.finditer(obs));parts={}
 for i,tag in enumerate(matches):
  lang=tag[1].lower();parts[lang]=obs[tag.end():matches[i+1].start() if i+1<len(matches) else len(obs)].strip()
 if set(parts)!=set(row['target_languages']):raise ValueError('Target language tags disagree with metadata')
 return m[1],parts

def parquet_rows(folder):
 files=sorted(folder.rglob('*.parquet'));random.Random(42).shuffle(files)
 for p in files:
  for batch in pq.ParquetFile(p).iter_batches(batch_size=1024):
   for row in batch.to_pylist():yield row

audit=json.loads(pathlib.Path('outputs/team5-1b-assessment/dataset_audit.json').read_text())
heldout=set();heldout_groups=set();old_val_grams=set();benchmark_grams=set();benchmark_short=set()
rejects=collections.Counter();validation_rows=[]
for line in pathlib.Path(r'D:\ERAv5\Week_4\golden_proxies_benchmark.jsonl').open(encoding='utf-8'):
 t=json.loads(line)['text'];w=words(t)
 if len(w)>=13:benchmark_grams.update(grams(t))
 elif len(w)>=5:benchmark_short.add(' '.join(w))
def benchmark_hit(t):
 if any(g in benchmark_grams for g in grams(t)):return True
 w=words(t)
 # References shorter than 13 words are compared at word boundaries, lengths 5..12.
 return any(' '.join(w[i:i+n]) in benchmark_short for n in range(5,13) for i in range(len(w)-n+1)) if benchmark_short else False

for item in audit['raw_files']:
 if set(item['permissions'])!={'validation'}:continue
 with gzip.open(item['path'],'rt',encoding='utf-8') as f:
  for line in f:
   x=json.loads(line);heldout.add(digest(x['text']));old_val_grams.update(grams(x['text']))
   if x.get('group_id'):heldout_groups.add(str(x['group_id']))
   if x.get('capability_lane') not in ('agentic','reasoning') and x.get('source_id')!='assignment4_samanantar_translated':
    validation_rows.append(dict(text=x['text'],language=x.get('language','unknown'),domain=x.get('capability_lane','unknown'),source_id=x.get('source_id','unknown'),license_id=x.get('license_id','unknown'),record_id=x.get('record_id',digest(x['text'])),group_id=x.get('group_id',''),origin='session13_validation',split='validation'))

# Block ALL Week 4 validation hubs and target hashes, not just the sampled validation portion.
val_count=collections.Counter();val_tokens=collections.Counter();val_pending=[]
for row in parquet_rows(W4/'pretraining_split/twm_val'):
 english,parts=unpack(row);heldout_groups.add(row['hub_hash']);heldout.add(digest(english))
 for lang,t in parts.items():
  heldout.add(digest(t))
  if lang in LANGS and val_tokens[lang]<10000 and not benchmark_hit(english):
   n=len(TOK.encode(t,add_special_tokens=False).ids)
   if n and val_tokens[lang]+n<=10000 and not benchmark_hit(t):
    validation_rows.append(dict(text=t,language=lang,domain='indic',source_id='week4_samanantar_target',license_id='cc-by-nc-4.0',record_id=row['hub_hash']+':'+lang,group_id=row['hub_hash'],origin='week4_validation',split='validation'))
    val_tokens[lang]+=n;val_count[lang]+=1
print('Heldout partition indexed; writing candidate',flush=True)

stats={split:{name:collections.defaultdict(lambda:{'documents':0,'content_tokens':0}) for name in ('domain','language','source')} for split in ('train','validation')}
seen={'train':set(),'validation':set()};totals={s:collections.Counter() for s in stats};handles={}
for split in stats:
 if (OUT/(split+'.jsonl.gz')).exists():raise FileExistsError('Use a new output directory; preserve previous dataset evidence')
 handles[split]=(gzip.open(OUT/(split+'.jsonl.gz'),'wt',encoding='utf-8'),(OUT/(split+'.tokens.uint32.bin')).open('wb'))

def write_batch(rows,split):
 if not rows:return
 encoded=TOK.encode_batch([x['text'] for x in rows],add_special_tokens=False)
 raw,binfile=handles[split]
 for x,e in zip(rows,encoded):
  h=digest(x['text'])
  if h in seen[split]:rejects[split+'_duplicate_text']+=1;continue
  if split=='train' and (h in heldout or h in seen['validation'] or str(x.get('group_id')) in heldout_groups):rejects['heldout_match']+=1;continue
  if not e.ids:rejects['empty_tokens']+=1;continue
  if benchmark_hit(x['text']):rejects[split+'_benchmark_proxy_match']+=1;continue
  seen[split].add(h);n=len(e.ids);offset=totals[split]['stored_tokens']
  ids=array.array('I',e.ids+[EOS])
  if ids.itemsize!=4:raise RuntimeError('Expected 32-bit unsigned storage')
  if sys.byteorder!='little':ids.byteswap()
  binfile.write(ids.tobytes());x=dict(x,content_sha256=h,content_tokens=n,token_offset=offset,stored_tokens=n+1)
  raw.write(json.dumps(x,ensure_ascii=False)+'\n');totals[split].update(documents=1,content_tokens=n,stored_tokens=n+1)
  for dim,key in [('domain',x['domain']),('language',x['language']),('source',x['source_id'])]:
   stats[split][dim][key]['documents']+=1;stats[split][dim][key]['content_tokens']+=n

for start in range(0,len(validation_rows),128):write_batch(validation_rows[start:start+128],'validation')
for item in audit['raw_files']:
 if set(item['permissions'])!={'train'}:continue
 rows=[]
 with gzip.open(item['path'],'rt',encoding='utf-8') as f:
  for line in f:
   x=json.loads(line)
   if x.get('capability_lane') in ('agentic','reasoning') or x.get('source_id')=='assignment4_samanantar_translated':
    rejects['excluded_instruction_reasoning_or_old_translated']+=1;continue
   rows.append(dict(text=x['text'],language=x.get('language','unknown'),domain=x.get('capability_lane','unknown'),source_id=x.get('source_id','unknown'),license_id=x.get('license_id','unknown'),record_id=x.get('record_id',digest(x['text'])),group_id=x.get('group_id',''),origin='session13_train',split='train'))
   if len(rows)==128:write_batch(rows,'train');rows=[]
 if rows:write_batch(rows,'train')
print('Base pool written; selecting balanced Indic additions',flush=True)

new_tokens=collections.Counter();new_docs=collections.Counter();pending=[]
def select_batch(candidates):
 if not candidates:return
 encs=TOK.encode_batch([x['text'] for x in candidates],add_special_tokens=False)
 selected=[]
 for x,e in zip(candidates,encs):
  lang=x['language'];n=len(e.ids);h=digest(x['text'])
  if not n or new_tokens[lang]+n>500000:continue
  if h in heldout or h in seen['train'] or h in seen['validation']:rejects['new_indic_exact_overlap']+=1;continue
  if benchmark_hit(x['text']):rejects['new_indic_proxy_match']+=1;continue
  # Reserve quota and emit immediately so duplicates cannot consume quota twice.
  before=totals['train']['content_tokens'];write_batch([x],'train')
  if totals['train']['content_tokens']>before:new_tokens[lang]+=n;new_docs[lang]+=1
for row in parquet_rows(W4/'pretraining_split/twm_train'):
 if all(new_tokens[l]>=499800 for l in LANGS):break
 if row['hub_hash'] in heldout_groups:rejects['new_indic_heldout_hub']+=1;continue
 english,parts=unpack(row)
 # Do not import translations of English held-out passages or known benchmark questions.
 if digest(english) in heldout or any(g in old_val_grams for g in grams(english)) or benchmark_hit(english):
  rejects['new_indic_english_reference_overlap']+=1;continue
 for lang,t in parts.items():
  if lang in LANGS and new_tokens[lang]<499800:
   pending.append(dict(text=t,language=lang,domain='indic',source_id='week4_samanantar_target',license_id='cc-by-nc-4.0',record_id=row['hub_hash']+':'+lang,group_id=row['hub_hash'],origin='week4_train',split='train'))
 if len(pending)>=128:select_batch(pending);pending=[]
if pending:select_batch(pending)
for raw,binfile in handles.values():raw.close();binfile.close()
if seen['train']&seen['validation']:raise RuntimeError('Train/validation exact text collision')
manifest=dict(status='RESEARCH_PILOT_CANDIDATE_NOT_TRAINED',model_target='100M parameters',tokenizer_sha256=hashlib.sha256(TP.read_bytes()).hexdigest(),tokenizer_vocab_size=TOK.get_vocab_size(),eos_token_id=EOS,token_storage='little-endian uint32; EOS appended per document; offsets in JSONL',seed=42,totals=totals,mixture=stats,added_indic_tokens=dict(new_tokens),added_indic_documents=dict(new_docs),added_validation_indic_tokens=dict(val_tokens),rejections=dict(rejects),inputs=dict(old_corpus=str(OLD),week4_train=str(W4/'pretraining_split/twm_train'),week4_validation=str(W4/'pretraining_split/twm_val')),checks=dict(exact_train_validation_overlap=0,train_unique_texts=len(seen['train']),validation_unique_texts=len(seen['validation']),all_week4_validation_target_hashes_blocked=True,all_week4_validation_hubs_blocked=True,benchmark_proxy='Local Week 4 GSM8K-test + ARC-Challenge-test questions: normalized 13-word matches and 5-12 word short-reference matches',cross_corpus_translation_check='English hub compared to prior held-out raw text hashes and 13-word phrases'),limitations=['Candidate uses CC-BY-NC-4.0 Samanantar material; preserve restricted-source provenance.','No fresh fluent human review of all languages or semantic/near-duplicate guarantee.','Code is still Python-only; math-heavy science coverage is unchanged.','Historical Week 4 cleaning cannot be undone; only target text is extracted, no new normalization of stored content.','Agentic and GSM8K reasoning lanes excluded from base-pretraining candidate.','Flat token streams require a loader respecting document boundaries and exact resume/data-order state; not a complete training harness.','Content tokens differ from assistant-only supervised target counts.'])
manifest['files']={}
for p in sorted(OUT.iterdir()):
 if p.suffix not in ('.gz','.bin'):continue
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 manifest['files'][p.name]=dict(bytes=p.stat().st_size,sha256=h.hexdigest())
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print(json.dumps({'totals':totals,'new_indic_tokens':new_tokens,'rejections':rejects},indent=2),flush=True)
