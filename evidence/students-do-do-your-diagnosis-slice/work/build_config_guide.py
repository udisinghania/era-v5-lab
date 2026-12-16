from pathlib import Path
import json,hashlib,re,sys
import yaml
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
base=Path('outputs/team5-master-review/teams/05-architecture').resolve();out=Path('outputs/team5-config-guide').resolve();out.mkdir(parents=True,exist_ok=True)
cfg=yaml.safe_load((base/'configs/config_v0.yaml').read_text(encoding='utf8'));tiny=yaml.safe_load((base/'configs/tiny_moe.yaml').read_text(encoding='utf8'))
ex={line.split('|',1)[0]:line.split('|',1)[1] for line in Path('work/config_explanations.txt').read_text(encoding='utf-8-sig').splitlines() if '|' in line}
stages=['stage_1_warmup','stage_2_main','stage_3_anneal']
for i,stage in enumerate(stages,1):
 prefix='data_curriculum.'+stage+'.'
 ex.update({prefix+'mixture_weights':'Samples the sole configured slice with probability one before floor adjustment. Weight order must match domain_labels; multi-slice weights must sum to one.',prefix+'router_temperature':'Uses unchanged router score temperature1. Values above one soften score differences; stage-boundary ramps interpolate this control.',prefix+'step_fraction':f'Allocates {10 if i==1 else 70 if i==2 else 20} percent of optimizer updates to stage{i}. All three fractions must sum to one.',prefix+'seq_len':'Leaves production context length open. Tiny keeps64 in every stage to isolate reproducibility instead of claiming context-extension quality gains.',prefix+'rope_theta':'Uses this stage-specific RoPE frequency base during training. Tiny holds all stages at1000000; a large theta does not establish long-context capability.',prefix+'moe_aux_loss_coeff':'Sets the target balancing-loss weight for this stage, overriding moe.aux_coefficient while curriculum is enabled. Boundary interpolation smooths changes.'})
def flat(obj,p=''):
 for k,v in obj.items():
  name=p+'.'+k if p else k
  if isinstance(v,dict):yield from flat(v,name)
  else:yield name,v
rows=list(flat(cfg));t=dict(flat(tiny));assert len(rows)==235
assert set(ex)=={k for k,v in rows},('Missing',set(k for k,v in rows)-set(ex),'extra',set(ex)-set(k for k,v in rows))
# Improve typography without changing exact key/value literals.
for k in ex:
 ex[k]=re.sub(r'(?<=[a-zA-Z])(?=\d)', ' ',ex[k]);ex[k]=re.sub(r'(?<=\d)(?=[a-zA-Z])',' ',ex[k])
labels={'meta':'Configuration identity','tokenizer':'Tokenizer identity and vocabulary','embedding':'Kronecker embedding and G4 interface','model':'Transformer backbone','reversibility':'Pending midpoint reversibility contract','attention':'Attention geometry and positional encoding','moe':'Experts routing and balancing','output':'Vocabulary projection and output loss','optimizer':'Parameter updates and width scaling','training':'Training execution','data':'Dataset ingestion and accounting','distributed':'Parallelism and memory contracts','data_curriculum':'Curriculum and token budgets','explainability':'Native diagnostics and SAE hooks','embeddings_ke2':'Language model head and future token loss','scheduler':'Learning rate schedule','precision':'Numerical precision','checkpointing':'Checkpoint state and retention','evaluation':'Heldout evaluation','monitoring':'Training health diagnostics'}
intros={
'embedding':'The reference maps token bytes to deterministic byte-position features and learns a projection into model width. With char_dim256 and pos_dim32, codec width is8192. Dynamic mode avoids the full expanded vocabulary codec table. G4 KE2 is not yet integrated.',
'model':'These controls determine residual width, depth, FFN widths, initialization and normalization. The tiny configuration has two width96 blocks; production dimensions remain intentionally open.',
'reversibility':'This section is an interface and acceptance contract only. No inverse or reversible backward is implemented. Tiny runs standard residual layers; activation checkpointing is a different mechanism.',
'attention':'Queries match keys to select values. The default tiny GQA uses three query heads sharing one KV head, with32 QK and32 value channels. MLA and differential settings are conditional; switching a mechanism does not make its reference an optimized production kernel.',
'moe':'Tiny logically combines one shared expert with two of eight routed experts. Dense reference execution still computes every expert, so logical top-k capacity is not an optimized sparse-compute benchmark.',
'optimizer':'The instructor-directed hybrid assigns eligible internal2D matrices to Muon and embeddings, head, router, norms and remaining parameters to AdamW. Every trainable parameter belongs to one group; norm/router decay is excluded. Width hooks remain experimental.',
'distributed':'The runtime is single-process FP32, with every parallel degree equal to one and ZeRO stage0. Parallelism and stage3 fields describe future ownership/precision contracts; changing numbers alone cannot create DDP or DeepSpeed execution.',
'data_curriculum':'The budget counts valid scored targets, not padded slots. Tiny scores18 targets per update although two64-position windows allocate128 slots. Accumulation and final-target masking meet the exact target budget. Ramps interpolate mixture weights, temperature and auxiliary coefficient, not sequence length.',
'explainability':'Detached activation hooks isolate Python, NumPy and PyTorch RNG effects. Measurements help diagnose training but do not prove causal explanations of reasoning. The random Top-K probe is untrained and disabled by default.',
'embeddings_ke2':'Despite this parent name, provider dimensions live in embedding.ke2. The default untied head alone has131072 times96 weights, or12582912 parameters. Lookup-based head alternatives are correctness references, not fused G4 decoding kernels.',
'evaluation':'Heldout evaluation uses eval mode and no gradients, with fixed windows and a consistent final-stage theta/temperature definition. Train measurements, fixed training probes and heldout metrics must remain separately labeled.',
'monitoring':'Thresholds are provisional warning rules requiring G8 calibration. Fatal NaN/Inf checks are separate. A30-step gate cannot naturally populate a100-update sustained-imbalance rule; synthetic tests cover it.'}
pretty=lambda v:'OPEN' if v is None else json.dumps(v,ensure_ascii=False,separators=(', ', ': '))
sha=hashlib.sha256((base/'configs/config_v0.yaml').read_bytes()).hexdigest()
opening=[('Purpose','This reference explains every one of the235 leaf settings in the submitted config_v0.yaml, why it was included, and the tiny override used for verification. It records rationale without changing any configuration or code.'),('How to read the values','The effective tiny configuration is the base YAML recursively merged with tiny_moe.yaml. OPEN means an explicitly pending dimension, not zero. A dash in the tiny column means the base value is inherited. A configured alternative may be inactive, validator-only or pending; its explanation identifies that boundary.'),('Decision status','G5 baseline values are provisional engineering controls, not claimed production optima. Instructor requirements, pinned artifacts and partner-team contracts have stronger authority. The exact inline source comments remain in config_v0.yaml. The235-setting count excludes28 parent mapping headers.'),('Verified scope','The archived final sign-off records104 passing tests and same-environment CPU/CUDA repeat, resume and XAI-isolation agreement for the tiny fixture. The last source-comment cleanup changed no keys or values; old training manifests retain the pre-cleanup config hash. These results are not100M Kaggle results or architecture-quality wins.')]
md=['# G5 Configuration Parameter Reference','', 'Snapshot date:27 October2026. Source files: `configs/config_v0.yaml` and `configs/tiny_moe.yaml`.','', 'Base configuration SHA256: `'+sha+'`.','']
opening=[(title,re.sub(r'(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])',' ',para)) for title,para in opening]
for title,para in opening:md+=['## '+title,'',para,'']
doc=Document();sec=doc.sections[0];sec.page_width=Inches(8.5);sec.page_height=Inches(11);sec.top_margin=sec.bottom_margin=Inches(.65);sec.left_margin=sec.right_margin=Inches(.7)
for name in ['Normal','Title','Subtitle','Heading 1','Heading 2','Heading 3']:
 st=doc.styles[name];st.font.name='Calibri';st.font.color.rgb=RGBColor(0,0,0)
normal=doc.styles['Normal'];normal.font.size=Pt(11);normal.paragraph_format.space_after=Pt(6);normal.paragraph_format.line_spacing=1.05
for name,size in [('Title',24),('Heading 1',16),('Heading 2',12)]:
 st=doc.styles[name];st.font.size=Pt(size);st.paragraph_format.keep_with_next=True
 st.paragraph_format.space_before=Pt(14 if name!='Title' else 0);st.paragraph_format.space_after=Pt(7)
doc.add_paragraph('G5 Configuration Parameter Reference','Title');doc.add_paragraph('Values rationale and implementation boundaries','Subtitle');doc.add_paragraph('27 October 2026  |  Week 1 architecture handover')
for title,para in opening:doc.add_heading(title,2);doc.add_paragraph(para)
doc.add_paragraph('Source snapshot SHA256');p=doc.add_paragraph(sha);p.runs[0].font.name='Consolas';p.runs[0].font.size=Pt(9)
header=sec.header.paragraphs[0];header.text='G5 Architecture  |  Configuration reference';header.runs[0].font.size=Pt(9)
footer=sec.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.RIGHT;footer.add_run('Page ')
fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');footer._p.append(fld)
def set_cell(cell,text,heading=False,mono=False):
 cell.text=text;cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
 for p in cell.paragraphs:
  p.paragraph_format.space_after=Pt(3);p.paragraph_format.space_before=Pt(3);p.paragraph_format.line_spacing=1.03
  for run in p.runs:run.font.size=Pt(10 if mono else 10.5);run.font.name='Consolas' if mono else 'Calibri';run.bold=heading;run.font.color.rgb=RGBColor(255,255,255) if heading else RGBColor(0,0,0)
 tcPr=cell._tc.get_or_add_tcPr();margins=OxmlElement('w:tcMar')
 for side in ['top','left','bottom','right']:
  el=OxmlElement('w:'+side);el.set(qn('w:w'),'85');el.set(qn('w:type'),'dxa');margins.append(el)
 tcPr.append(margins)
def table_for(records):
 table=doc.add_table(rows=1,cols=3);table.alignment=WD_TABLE_ALIGNMENT.CENTER;table.autofit=False
 widths=[2.0,1.25,3.85]
 for cell,w in zip(table.rows[0].cells,widths):cell.width=Inches(w)
 pr=table._tbl.tblPr;borders=OxmlElement('w:tblBorders')
 for side in ['top','left','bottom','right','insideH','insideV']:
  el=OxmlElement('w:'+side);el.set(qn('w:val'),'single');el.set(qn('w:sz'),'4');el.set(qn('w:color'),'D9D9D9');borders.append(el)
 pr.append(borders)
 for cell,text in zip(table.rows[0].cells,['Setting','Base and tiny','Purpose and importance']):
  set_cell(cell,text,True);shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'243746');cell._tc.get_or_add_tcPr().append(shade)
 repeat=OxmlElement('w:tblHeader');table.rows[0]._tr.get_or_add_trPr().append(repeat)
 for index,(key,val) in enumerate(records):
  cells=table.add_row().cells
  for cell,w in zip(cells,widths):cell.width=Inches(w)
  shown=key.split('.')[-1]
  value=pretty(val)
  if key=='tokenizer.sha256':value='Pinned SHA256\nSee fingerprint'
  if key in t and t[key]!=val:value+='\nTiny '+pretty(t[key])
  set_cell(cells[0],shown,mono=True);set_cell(cells[1],value);set_cell(cells[2],ex[key]);cells[1].paragraphs[0].alignment=WD_ALIGN_PARAGRAPH.CENTER
  trPr=cells[0]._tc.getparent().get_or_add_trPr();avoid=OxmlElement('w:cantSplit');trPr.append(avoid)
  if index%2==1:
   for cell in cells:
    shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'F3F6F8');cell._tc.get_or_add_tcPr().append(shade)
 doc.add_paragraph('')
for num,(section,obj) in enumerate(cfg.items(),1):
 title=str(num)+' '+labels[section];md+=['## '+title,''];doc.add_heading(title,1)
 if section in intros:md+=[intros[section],''];doc.add_paragraph(intros[section])
 direct=[(k,v) for k,v in rows if k.startswith(section+'.') and '.' not in k[len(section)+1:]]
 groups=[(None,direct)]
 for sub,value in obj.items():
  if isinstance(value,dict):groups.append((sub,[(k,v) for k,v in rows if k.startswith(section+'.'+sub+'.')]))
 for sub,records in groups:
  if not records:continue
  if sub:
   heading={'stage_1_warmup':'Stage 1 warmup','stage_2_main':'Stage 2 main','stage_3_anneal':'Stage 3 annealing','ke2':'G4 output interface','rope_scaling':'RoPE scaling','sae_probe':'SAE probe','adamw':'AdamW','muon':'Muon'}.get(sub,sub.replace('_',' '))
   doc.add_heading(heading,2);md+=['### '+heading,'']
  md+=['| Setting | Base value | Tiny override | Purpose and importance |','|---|---|---|---|']
  for key,val in records:md+=['| `'+key+'` | `'+pretty(val)+'` | '+('`'+pretty(t[key])+'`' if key in t else 'Inherited')+' | '+ex[key]+' |']
  md+=[''];table_for(records)
  if section=='tokenizer' and sub is None:
   md+=['Tokenizer file fingerprint: `'+cfg['tokenizer']['sha256']+'`.',''];doc.add_paragraph('Tokenizer file fingerprint');p=doc.add_paragraph(cfg['tokenizer']['sha256']);p.runs[0].font.name='Consolas';p.runs[0].font.size=Pt(9)
appendices=[('How the settings work together',[
'Text is tokenized into pinned IDs, mapped through the Kronecker reference, processed by attention and dense/shared/routed FFNs, normalized and projected into vocabulary logits. CE trains next-token prediction; separate auxiliary objectives influence routing or stability.',
'With curriculum active, stage seq_len and rope_theta control training, and stage moe_aux_loss_coeff overrides the static MoE coefficient. Fixed heldout evaluation uses the final-stage theta and temperature definition. Tiny deliberately keeps theta and context length constant.',
'The three fractions0.1,0.7,0.2 allocate a30-update run into steps1 to3,4 to24, and25 to30. WSD warms for3 updates, stays at peak through24, then decays toward10 percent of peak. Stage-boundary interpolation changes selected controls over two steps.',
'Tiny uses hidden96, two layers, three query heads sharing one KV head, QK/value width32, eight routed experts with top-two selection, one shared expert, expert widths192, FP32, batch_size2 and18 valid targets per update. It sees540 scored targets over30 updates, not a full pretraining corpus.',
'CE is summed negative log likelihood divided by valid targets. Perplexity is exp of CE. BPB divides summed negative log likelihood by ln2 times the exact scored UTF-8 byte count. Heldout versions exclude every auxiliary objective.',
'An ordinary tiny untied head contains131072 times96 weights, or12582912 parameters, explaining why a two-layer width96 network totals about14.4M parameters.',
'For reconstruction comparisons, acceptable error is at most atol plus rtol times the absolute reference. The reversible tolerances are proposed acceptance bars; no reversible reconstruction result has been measured.',
'Checkpoint resume needs model, optimizer, scheduler, curriculum, router buffers, sampler, RNG and monitoring history. Model weights alone cannot generally reproduce the uninterrupted trajectory.']),
('Pending work and decision tracking',[
'Await actual G4 KE2 shape/provider and TSAI production dimensions. Midpoint equations/inverse/backward, ZeRO3/parallel execution, mixed precision and external G8 logger integration remain pending. Config contracts do not implement these capabilities.',
'Each future change should record the exact key, old/new value, reason or hypothesis, source or owner, experiment identifier, token budget, metric/pass bar, actual result and approval status. Keep provisional defaults separate from measured winners.',
'For example, changing optimizer.adamw.beta2 from0.999 to0.95 is an ablation proposal, not a recommendation established by the fixture. Compare equal token budgets and fixed real holdout windows on paired seeds before adoption.',
'The provenance for each key is its inline source comment in the YAML. Instructor requirements, G4/G7/G8 contracts, artifact identities and G5 engineering hypotheses are different evidence classes. Do not relabel provisional control values as instructor-approved production choices.'])]
for title,paras in appendices:
 md+=['## '+title,''];doc.add_heading(title,1)
 for para in paras:
  para=re.sub(r'(?<=[a-zA-Z])(?=\d)',' ',para);para=re.sub(r'(?<=\d)(?=[a-zA-Z])',' ',para)
  md+=[para,''];doc.add_paragraph(para)
md+=['## Change record template','','| Date | Key | Old value | Proposed value | Why and source | Experiment and pass bar | Result | Decision |','|---|---|---|---|---|---|---|','| | | | | | | | |','']
doc.add_heading('Change record template',1);doc.add_paragraph('For each change, record date, exact key, previous value, proposed value, rationale/source, experiment/pass bar, result and decision. Keep this record with the configuration revision.')
mdtext='\n'.join(md);(out/'README.md').write_text(mdtext,encoding='utf8');doc.core_properties.title='G5 Configuration Parameter Reference';doc.core_properties.subject='Rationale for every config_v0.yaml parameter';doc.core_properties.author='G5 Architecture Team';
for border in list(doc.styles.element.iter(qn('w:pBdr'))):border.getparent().remove(border)
doc.save(out/'G5_Config_Parameter_Reference.docx')
# All keys must occur in Markdown and each has a substantive rationale.
assert all(('`'+key+'`') in mdtext for key,val in rows)
(out/'coverage.json').write_text(json.dumps({'leaf_settings':len(rows),'explained_settings':len(ex),'base_sha256':sha,'all_keys_covered':True},indent=2),encoding='utf8')
print(out);print('235 of 235 parameters explained');print('DOCX bytes',(out/'G5_Config_Parameter_Reference.docx').stat().st_size)
