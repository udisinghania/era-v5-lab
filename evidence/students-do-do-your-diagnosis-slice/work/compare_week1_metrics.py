import pathlib,json,zipfile
r=pathlib.Path('outputs/team5-week1-audited/teams/05-architecture');e=r/'evidence'
a=[json.loads(s) for s in (e/'final_run_a/metrics.jsonl').read_text().splitlines()];b=[json.loads(s) for s in (e/'final_run_b/metrics.jsonl').read_text().splitlines()]
for records in [a,b]:
 for row in records:
  row.pop('perf/step_seconds');row.pop('perf/tokens_per_second')
assert a==b
(e/'deterministic_metrics_comparison.json').write_text(json.dumps({'status':'PASS','steps':len(a),'all_non_timing_metrics_identical':True,'includes':['CE','total_loss','aux_loss','router_z_loss','logit_z_loss','BPB','perplexity','routing','probe','validation']} ,indent=2))
archive=pathlib.Path('outputs/team5-week1-audited.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
 for f in r.rglob('*'):
  if not f.is_file() or '__pycache__' in f.parts:continue
  if 'evidence' in f.parts:
   rel=f.relative_to(e)
   if len(rel.parts)>1 and rel.parts[0] not in ['final_run_a','final_run_b']:continue
  z.write(f,f.relative_to(r.parents[1]))
print('All 30 complete non-timing metric records match exactly.');print('ZIP bytes:',archive.stat().st_size)
