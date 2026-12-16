import json,gzip,pathlib,collections,hashlib
from tokenizers import Tokenizer
root=pathlib.Path(r'C:\Users\udisi\Documents\Codex\2026-09-19\wat\outputs\Corpus_20M_v1')
tok=Tokenizer.from_file(r'D:\github_repos\BrahmicTokenizer-131K\tokenizer.json')
audit=json.loads(pathlib.Path('outputs/team5-1b-assessment/dataset_audit.json').read_text())
groups={name:collections.defaultdict(lambda:{'documents':0,'tokens':0}) for name in ['lane','source','language','license','lane_language','lane_source']}
hashes={'train':set(),'validation':set()};ids={'train':set(),'validation':set()};train_docs=0
for item in audit['raw_files']:
 permission=set(item['permissions'])
 if permission not in ({'train'},{'validation'}):continue
 split=next(iter(permission));p=pathlib.Path(item['path']);batch=[]
 def consume(batch):
  global train_docs
  encs=tok.encode_batch([x['text'] for x in batch],add_special_tokens=False) if split=='train' else [None]*len(batch)
  for x,e in zip(batch,encs):
   hashes[split].add(hashlib.sha256(x['text'].encode()).hexdigest())
   if x.get('group_id'):ids[split].add(str(x['group_id']))
   if split!='train':continue
   train_docs+=1;n=len(e.ids);lane=str(x.get('capability_lane','unknown'));source=str(x.get('source_id','unknown'));lang=str(x.get('language','unknown'));lic=str(x.get('license_id','unknown'))
   for name,key in [('lane',lane),('source',source),('language',lang),('license',lic),('lane_language',lane+' / '+lang),('lane_source',lane+' / '+source)]:
    groups[name][key]['documents']+=1;groups[name][key]['tokens']+=n
 with gzip.open(p,'rt',encoding='utf-8') as f:
  for line in f:
   x=json.loads(line)
   if not isinstance(x.get('text'),str):continue
   batch.append(x)
   if len(batch)==128:consume(batch);batch=[]
 if batch:consume(batch)
total=sum(v['tokens'] for v in groups['lane'].values())
report={'scope':'All raw train-only text fields, exact Brahmic content tokens; metadata labels not independently verified; no training','train_documents':train_docs,'train_tokens':total,'groups':{name:{k:dict(v,percent=round(v['tokens']/total*100,3)) for k,v in sorted(vals.items(),key=lambda a:-a[1]['tokens'])} for name,vals in groups.items()},'split_checks':{'exact_raw_text_train_validation_overlap':len(hashes['train']&hashes['validation']),'group_id_train_validation_overlap':len(ids['train']&ids['validation']),'unique_train_texts':len(hashes['train']),'limitations':'Exact text and existing group IDs only; not semantic/near-duplicate or external benchmark checks'}}
out=pathlib.Path('outputs/team5-1b-assessment/mixture_audit.json');out.write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
