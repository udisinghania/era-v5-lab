"""Compare loss traces; never compare timing bytes as a reproducibility claim."""
import argparse,json,pathlib

def main():
 p=argparse.ArgumentParser();p.add_argument('a');p.add_argument('b');p.add_argument('--cross-setup',action='store_true');p.add_argument('--atol',type=float,default=1e-5);args=p.parse_args()
 a,b=map(pathlib.Path,(args.a,args.b))
 for root in (a,b):
  if not (root/'COMPLETED.json').exists():raise ValueError('Incomplete run: '+str(root))
 manifests=[json.loads((root/'manifest.json').read_text()) for root in (a,b)]
 common=['config','tokenizer_sha256','dataset_manifest_sha256','source_hashes','effective_global_batch']
 fixed=['backend','world_size','device','gpu','torch_version','cuda_version','python_version','precision','gradient_accumulation']
 for key in common+([] if args.cross_setup else fixed):
  if manifests[0][key]!=manifests[1][key]:raise ValueError('Incompatible setup: '+key)
 results={}
 for name in ['loss_trace','validation_trace']:
  paths=[root/(name+'.jsonl') for root in (a,b)]
  if not args.cross_setup:
   if paths[0].read_bytes()!=paths[1].read_bytes():raise ValueError('Trace bytes differ: '+name)
   results[name]='byte-identical'
  else:
   rows=[[json.loads(line) for line in path.read_text().splitlines()] for path in paths]
   if len(rows[0])!=len(rows[1]):raise ValueError('Trace lengths differ')
   maximum=0.0
   for x,y in zip(*rows):
    if x.keys()!=y.keys() or x['step']!=y['step']:raise ValueError('Trace events differ')
    for k in x:
     if k=='step':continue
     if 'loss' in k:maximum=max(maximum,abs(x[k]-y[k]))
     elif x[k]!=y[k]:raise ValueError('Different metric denominator')
   if maximum>args.atol:raise ValueError(f'{name} difference {maximum} exceeds {args.atol}')
   results[name]=dict(max_absolute_difference=maximum,atol=args.atol)
 print(json.dumps(dict(status='PASS',results=results),indent=2))
if __name__=='__main__':main()
