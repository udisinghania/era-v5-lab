import json,html
from pathlib import Path
base=Path(__file__).resolve().parent/'session14-catalog'
rows=json.loads((base/'enriched-results.json').read_text(encoding='utf-8'))
out=Path(__file__).resolve().parent.parent/'outputs';out.mkdir(exist_ok=True)
shortlist={
 'udisinghania':('First audit: our own controlled baseline','README reports 20.17M dense to 54.69M MoE, matched dense continuation, conversion checks and published LFS weights. GELU, learned positions, 8,192 vocabulary, AdamW and one training seed differ from capstone requirements. Original optimizer-resume checkpoints are local; published final weights do not establish optimizer-state availability.'),
 'pradeep-kumar-gs':('Expert-growth methods and negative results','README reports copy/drop/partition comparisons and 8-to-32 expert expansion, including sampled routing. Useful conversion/tests and unsuccessful-growth evidence; GELU/AdamW and old budgets require adaptation. Checkpoint availability has not been established.'),
 'kunal2016':('Repeated-seed experiment design','README reports three-seed variants, dense control and clone-routing comparisons. dense.pt and moe.pt appear in the public file listing. Character-level models are below the capstone size range; old results are not Muon evidence.'),
 'TharunSivamani':('Training/recovery implementation','README documents dense-to-MoE commands, checkpoint contents and stage-specific resume, with performance backends. Expected output filenames are not proof that trained weights are publicly available. Full code/results audit pending.'),
 'RaviNaik':('Larger dense-source candidate','README reports a 51.2M dense nanoGPT source, dense-continuation control and 110M upcycled MoE. One seed and GPT-2 setup; the MoE exceeds 100M. Actual checkpoint access and compatibility remain unchecked.'),
 'pyru':('Small SwiGLU conversion reference','README reports a 1.07M dense SwiGLU model and copy/drop comparisons. Useful for understanding mechanics; character-level, one seed, very small scale and AdamW do not satisfy current experiment requirements.'),
 'patilvijay23':('Conversion and document-boundary reference','README reports a roughly 19.9M dense model converted to four experts, with peS2o/WordPiece data and boundary handling. Different tokenizer/model and short historical training; inspect saved outputs before relying on conclusions.'),
 'f20201351h-maker':('Optimizer-state transfer reference','README describes preserving unchanged AdamW state and slicing expert moments by inherited neuron indices. Valuable state-mapping precedent, but not a ready Muon transformation or independently verified checkpoint.'),
 'sourav-dhar':('Second-seed and expert-growth evidence','README discusses second-seed repeats, expert-growth and balancing experiments, including negative findings. Inspect exact run artifacts and controls before transferring conclusions.'),
}
esc=html.escape
def link(url,label):return f'<a href="{esc(url,quote=True)}">{esc(label)}</a>'
locations=sum(len(r['submissions']) for r in rows)
people=sum(bool(r['submissions']) for r in rows)
readme_people=sum(any(s.get('moe_context') for s in r['submissions']) for r in rows)
repo_count=sum(len(r['repositories_screened']) for r in rows)
parts=['<!doctype html><html lang="en"><meta charset="utf-8"><title>Session 14 reuse catalog</title><style>body{font:15px/1.5 system-ui;margin:32px;color:#172033;max-width:1600px}h1,h2{line-height:1.2}table{border-collapse:collapse;width:100%;margin:20px 0}th,td{border:1px solid #d6dce5;padding:10px;vertical-align:top;text-align:left}th{background:#eef2f8}tr:nth-child(even){background:#fafbfd}a{color:#1855aa}small{color:#566174}.note{padding:16px;background:#fff4d6}ul{padding-left:20px}code{overflow-wrap:anywhere}</style>',
 '<h1>Session 14 assignments: reuse catalog for G5 growth</h1><p>Public-source screening on 28 November 2026 IST. Planning only; no code executed, checkpoints loaded, weights downloaded or messages sent.</p>',
 f'<p><strong>{len(rows)} contributors</strong> in the retrieved GitHub roster; <strong>{repo_count} candidate repository listings screened</strong>; <strong>{locations} candidate locations across {people} contributors</strong>; <strong>{readme_people} contributors with a located README discussing MoE/upcycling</strong>.</p>',
 '<div class="note"><strong>Coverage limits:</strong> GitHub API returned 94 contributors, not a class roster of 100. Public repository names/descriptions and up to five selected candidate repositories per contributor were screened, with limited directory descent. The API limit was reached after 58 repository lists; public profile pages supplied fallback discovery for the rest. One repository list remained incomplete. A missing result does not mean no assignment exists: private, renamed, unlinked, old-branch or unusual-path submissions can be missed. Directory and README screening is not a source-code/results audit.</div>',
 '<h2>What we should reuse</h2><p>Shortlist code, trained artifacts and test methods separately. Historical results inform hypotheses; they do not substitute for the current tokenizer/formats, shape-based Muon rule, two training seeds, required parameter/token ranges, held-out-byte BPB, speed/memory and kill/resume evidence. Copy with attribution and record the source revision and applicable license. Checkpoint filenames or LFS pointers establish a location, not downloadability, integrity, optimizer state or compatibility.</p>',
 '<h2>Priority review queue</h2><table><tr><th>Contributor</th><th>Purpose</th><th>What is reported / what remains unchecked</th></tr>']
for login,(purpose,note) in shortlist.items():
 r=next(x for x in rows if x['login']==login)
 s=next((s for s in r['submissions'] if s.get('moe_context')),r['submissions'][0] if r['submissions'] else None)
 parts.append(f'<tr><td>{link(s["url"],login) if s else esc(login)}</td><td>{esc(purpose)}</td><td>{esc(note)}</td></tr>')
parts+=['</table><h2>All contributors: bounded discovery results</h2><p>“README context” means its text discusses MoE/upcycling. Flags below are keyword mentions, not verified implementation or completed experiments. “Not located” is a search status, not an assessment of the contributor.</p><table><tr><th>Contributor</th><th>Search status</th><th>Located candidates and evidence leads</th><th>Repositories screened / limitations</th></tr>']
compact=[]
for r in rows:
 subs=[];items=[]
 for s in r['submissions']:
  status='Directory inaccessible/unparsed' if s.get('error') else 'README context located' if s.get('moe_context') else 'Directory candidate; not confirmed from README'
  flags=[k.replace('_mentioned','').replace('_',' ') for k,v in s.get('signals',{}).items() if v]
  subs.append({'repo':s['repo'],'path':s['path'],'url':s['url'],'commit':s.get('commit'),'status':status,'readme_mentions':flags,'checkpoint_filenames':s.get('listed_checkpoints',[]),'error':s.get('error')})
  body=link(s['url'],s['repo']+('/'+s['path'] if s['path'] else ''))+'<br><small>'+esc(status)
  if s.get('commit'):body+='; revision '+esc(s['commit'][:12])
  if flags:body+='<br>README mentions: '+esc(', '.join(flags))
  if s.get('listed_checkpoints'):body+='<br>Listed files: '+esc(', '.join(s['listed_checkpoints']))
  items.append('<li>'+body+'</small></li>')
 status='MoE README located' if any(s.get('moe_context') for s in r['submissions']) else 'Candidate directory located' if r['submissions'] else 'Not located in this scan'
 scan='<br>'.join(link(e['url'],e['repo'])+(' — '+esc(e['error']) if e.get('error') else '') for e in r['repositories_screened']) or 'No matching public repository selected'
 if r['candidate_repositories']>len(r['repositories_screened']):scan+='<br><small>Additional candidates not screened; five-repository/name-filter limit.</small>'
 if not r['discovery_complete']:scan+='<br><strong>Repository listing incomplete.</strong>'
 parts.append(f'<tr><td>{link("https://github.com/"+r["login"],r["login"])}</td><td>{esc(status)}</td><td><ul>{"".join(items)}</ul></td><td>{scan}</td></tr>')
 compact.append({'login':r['login'],'status':status,'repository_listing_complete':r['discovery_complete'],'candidate_repositories':r['candidate_repositories'],'repositories_screened':r['repositories_screened'],'submissions':subs})
parts+=['</table><h2>Next planning decision</h2><p>Audit Udit’s existing assignment first, then the most relevant expert-expansion/state-transfer references. For each, verify model/tokenizer compatibility, true trained checkpoint availability, optimizer state, producing commands and raw results. Select a baseline only after this audit. Do not train a replacement dense seed before checking these artifacts. No claim of equal-compute superiority or current-capstone completion follows from this catalog.</p></html>']
(out/'session14-reuse-catalog.html').write_text(''.join(parts),encoding='utf-8')
(out/'session14-reuse-catalog.json').write_text(json.dumps({'date_ist':'2026-11-28','coverage':'Bounded public-source discovery; not exhaustive assignment or code verification','contributors':compact},indent=2),encoding='utf-8')
print('Published',len(compact),'contributor rows;',repo_count,'repositories;',locations,'locations;',readme_people,'contributors with MoE README context')
