from pathlib import Path
import ast,json,re,csv,sys,yaml
r=Path('outputs/team5-master-review/teams/05-architecture').resolve();sys.path.insert(0,str(r/'harness'));from source_audit import audit_text
text=(r/'configs/config_v0.yaml').read_text(encoding='utf8');config=yaml.safe_load(text);e=r/'evidence/signoff';e.mkdir(exist_ok=True)
rows=audit_text(text);allrows=audit_text(text,include_containers=True);pending=set(json.loads((r/'harness/pending_size_fields.json').read_text()))
def lookup(k):
 v=config
 for part in k.split('.'):v=v[part]
 return v
contracts={
'tokenizer.pad_multiple':'Alignment validation only; padded_vocab_size controls actual head width.',
'model.ffn_multiple_of':'FFN alignment constraint only; concrete FFN widths instantiate layers.',
'moe.activation':'Only SwiGLU accepted; expert activation is fixed, not an arbitrary runtime selector.',
'optimizer.mup_attention_scaling':'Only inverse_head_dim accepted; mup_enabled activates that fixed scaling rule.',
'meta.schema_version':'Schema version, enforced; not an architecture switch.',
'meta.profile':'Validator profile and fixture/research gate.',
'meta.target':'Descriptive metadata; no domain-specific behavior (intentionally).',
'tokenizer.identifier':'Artifact label only; SHA256 is authoritative at runtime.',
'embedding.output_dim':'Validator alias for post-adapter model width; runtime uses model.hidden_size.',
'embedding.type':'Only kronecker accepted; enforced fixed capability.',
'embedding.implementation':'Only vendored reference_v1 accepted; not a G4 module loader.',
'embedding.ke2.layout':'Only batch_sequence_hidden supported; enforced interface.',
'embedding.ke2.adapter':'Legacy alias fixed to none; actual projection is ke2_projection_adapter.',
'model.norm_type':'Only RMSNorm implemented; validator-enforced capability.',
'model.norm_gain':'Must remain true; gain parameters retained.',
'model.norm_placement':'pre_norm/peri_norm changes block normalization.',
'model.residual':'Only standard executable; midpoint is pending in reversibility.',
'attention.qk_norm':'Validated alias of use_qk_norm, not a second toggle.',
'attention.bias':'Must be false; no ignored arbitrary attention biases.',
'attention.dropout':'Must be zero for this reference; no dropout runtime implemented.',
'moe.num_shared_experts':'Validated alias of shared_experts; change both in overrides.',
'moe.dropless':'Validated alias of dropless_moe; change both in overrides.',
'optimizer.embedding_weight_decay':'Validated alias of ke2_wd; change both in overrides.',
'data.bpb_denominator':'Fixed exact_scored_token_bytes accounting, enforced.',
'data.document_attention':'Fixed isolated document windows, enforced.',
'data.loss_normalization':'Fixed valid_tokens summed objective, enforced.',
'data_curriculum.enforce_token_batch_invariance':'Must be true; runtime trims final targets to exact VALID-token budget.',
'data_curriculum.reset_position_ids_on_eos':'Must be true; boundary_metadata always resets positions.',
'data_curriculum.intra_document_causal_mask':'Must be true; document equality mask always active.',
'data_curriculum.packing_mode':'Only document_isolated supported; no general bin packing.',
'data_curriculum.fim_rate':'Only zero accepted; FIM markers/transforms unimplemented.',
'explainability.track_perplexity_and_bpb':'Must be true; mandatory metric policy, not a disable switch.',
'evaluation.exclude_aux_loss_from_val':'Must be true; validation always CE-only.',
'evaluation.compute_token_ppl':'Must be true; mandatory PPL output.',
'evaluation.compute_bpb':'Must be true; mandatory exact byte accounting.'}
for key in [row['setting'] for row in rows]:
 if key.startswith('reversibility.') and key!='reversibility.enabled':contracts[key]='Pending reconstruction/backward contract; validated, no reversible computation.'
 if key.startswith('distributed.') and key!='distributed.activation_checkpointing':contracts[key]='Distributed contract/guard only; CLI runtime rejects nontrivial topology or ZeRO-3. No collectives or sharding.'
 if key.startswith('precision.') and key!='precision.allow_tf32':contracts[key]='Fixed float32 capability enforced by validator; no dtype conversion runtime.'
files={name:(r/'harness'/name).read_text(encoding='utf8').splitlines() for name in ['check_config.py','model.py','optimizers.py','input_utils.py','train.py','monitoring.py']}
ledger=[]
for row in allrows:
 k=row['setting'];leaf=k in {x['setting'] for x in rows};v=lookup(k)
 evidence=[]
 if leaf:
  tail=k.split('.')[-1];pat=re.compile(r"['\"]"+re.escape(tail)+r"['\"]")
  for name,lines in files.items():
   hits=[str(i) for i,line in enumerate(lines,1) if pat.search(line)]
   if hits:evidence.append(name+':'+','.join(hits[:8]))
 status='grouping' if not leaf else 'descriptive_metadata' if k in ['meta.target','tokenizer.identifier'] else 'validated_contract_or_alias' if k in contracts else 'runtime_control'
 if leaf and k not in contracts and not evidence:status='REVIEW_REQUIRED_NO_LITERAL_EVIDENCE'
 ledger.append(dict(key=k,line=row['line'],value=v,source=row['source'],pending=k in pending,status=status,notes=contracts.get(k,'See runtime key/loop evidence; values may be inactive for the selected mechanism or disabled probe.'),literal_evidence=evidence))
(e/'settings_ledger.json').write_text(json.dumps(ledger,indent=2),encoding='utf8')
summary={'leaf_settings':len(rows),'parent_settings':len(allrows)-len(rows),'pending_sizes':len(pending),'missing_sources':[row['setting'] for row in allrows if 'MISSING_SOURCE' in row['issues']],'vague_sources':[row['setting'] for row in allrows if 'VAGUE_SOURCE' in row['issues']],'undeclared_missing_values':[row['setting'] for row in rows if 'MISSING_VALUE' in row['issues'] and row['setting'] not in pending]}
(e/'source_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
md=['# Complete config setting and source ledger','', 'Every parent and leaf is recorded below. Runtime-control evidence is a literal-key index, not a claim that all alternatives are active in the tiny profile. Dynamic loop reads are included in the companion source. Contract/alias rows have no independent architectural effect. Metadata is intentionally descriptive.','', '| Line | Key | Default | Role | Source | Python evidence / qualification |','|---:|---|---|---|---|---|']
for row in ledger:
 value='mapping' if isinstance(row['value'],dict) else json.dumps(row['value']);notes=row['notes'] if row['status']!='runtime_control' else '; '.join(row['literal_evidence'])
 md.append('| '+str(row['line'])+' | `'+row['key']+'` | '+value.replace('|','/')+' | '+row['status']+' | '+row['source'].replace('|','/')+' | '+notes.replace('|','/')+' |')
(r/'CONFIG_SETTING_LEDGER.md').write_text('\n'.join(md)+'\n',encoding='utf8')
literals=[]
for name in ['model.py','optimizers.py','input_utils.py','train.py']:
 lines=files[name]
 for node in ast.walk(ast.parse('\n'.join(lines))):
  if isinstance(node,ast.Constant) and type(node.value) in (int,float):
   literals.append({'file':name,'line':node.lineno,'literal':repr(node.value),'statement':lines[node.lineno-1].strip()})
with (e/'numeric_literals.csv').open('w',newline='',encoding='utf8') as f:
 w=csv.DictWriter(f,fieldnames=['file','line','literal','statement']);w.writeheader();w.writerows(sorted(literals,key=lambda x:(x['file'],x['line'])))
print(json.dumps(summary,indent=2));print('Unresolved literal references:',[r['key'] for r in ledger if r['status'].startswith('REVIEW')]);print('Numeric literal occurrences:',len(literals))
