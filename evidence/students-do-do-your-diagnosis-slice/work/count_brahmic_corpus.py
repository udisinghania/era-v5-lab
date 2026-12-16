exec(open('work/audit_1b_inputs.py',encoding='utf-8-sig').read().split('files=sorted')[0])
report=json.loads(pathlib.Path('outputs/team5-1b-assessment/dataset_audit.json').read_text())
for item in report['raw_files']:
 batch=[];total=0
 with gzip.open(item['path'],'rt',encoding='utf-8') as f:
  for line in f:
   x=json.loads(line);text=x.get('text')
   if not isinstance(text,str):continue
   batch.append(text)
   if len(batch)==128:
    total+=sum(len(e.ids) for e in tok.encode_batch(batch,add_special_tokens=False));batch=[]
 if batch:total+=sum(len(e.ids) for e in tok.encode_batch(batch,add_special_tokens=False))
 item['exact_brahmic_content_tokens']=total
report['exact_brahmic_train_content_tokens']=sum(x['exact_brahmic_content_tokens'] for x in report['raw_files'] if set(x['permissions'])=={'train'})
report['exact_brahmic_validation_content_tokens']=sum(x['exact_brahmic_content_tokens'] for x in report['raw_files'] if set(x['permissions'])=={'validation'})
report['exact_count_note']='All raw text fields retokenized in memory; no token shards written. Counts exclude newly added boundaries/padding and do not reconstruct prior assistant-only loss masks.'
pathlib.Path('outputs/team5-1b-assessment/dataset_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print({k:v for k,v in report.items() if k.startswith('exact')})
