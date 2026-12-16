import array,gzip,hashlib,json,pathlib,random,sys
from tokenizers import Tokenizer
root=pathlib.Path('outputs/team5-pilot-data-v0');manifest=json.loads((root/'manifest.json').read_text());tok=Tokenizer.from_file(r'D:\github_repos\BrahmicTokenizer-131K\tokenizer.json');checks=[];split_hashes={};split_groups={}
for split in ['train','validation']:
 ids=array.array('I')
 with (root/(split+'.tokens.uint32.bin')).open('rb') as f:ids.fromfile(f,(root/(split+'.tokens.uint32.bin')).stat().st_size//4)
 if sys.byteorder!='little':ids.byteswap()
 assert len(ids)==manifest['totals'][split]['stored_tokens'];assert max(ids)<131072
 offset=0;count=0;content=0;hashes=set();groups=set();samples=[];rng=random.Random(42)
 with gzip.open(root/(split+'.jsonl.gz'),'rt',encoding='utf-8') as f:
  for line in f:
   x=json.loads(line);assert x['split']==split;assert x['token_offset']==offset;assert x['stored_tokens']==x['content_tokens']+1;assert ids[offset+x['content_tokens']]==36
   assert x['content_sha256'] not in hashes;hashes.add(x['content_sha256']);groups.add(str(x['group_id']));count+=1;content+=x['content_tokens']
   if len(samples)<256:samples.append(x)
   else:
    index=rng.randrange(count)
    if index<256:samples[index]=x
   offset+=x['stored_tokens']
 for x in samples:
  expected=tok.encode(x['text'],add_special_tokens=False).ids+[36];assert list(ids[x['token_offset']:x['token_offset']+x['stored_tokens']])==expected
 assert count==manifest['totals'][split]['documents'];assert content==manifest['totals'][split]['content_tokens'];assert offset==len(ids)
 split_hashes[split]=hashes;split_groups[split]=groups
 checks.append(f'{split}: all offsets, EOS, unique hashes, vocabulary bounds and counts verified; 256 seeded reservoir records retokenized')
assert not (split_hashes['train']&split_hashes['validation']);assert not (split_groups['train']&split_groups['validation'])
checks.append('Train/validation exact-text hashes and group IDs disjoint')
for name,expected in manifest['files'].items():
 h=hashlib.sha256()
 with (root/name).open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 assert h.hexdigest()==expected['sha256']
checks.append('All generated data file SHA256 values match manifest')
(root/'validation_checks.json').write_text(json.dumps(dict(status='PASS',checks=checks,limitations='Structural tests and sampled retokenization; not fluent-language or model-quality evaluation.'),indent=2),encoding='utf-8')
print('PASS',len(checks),'checks')
