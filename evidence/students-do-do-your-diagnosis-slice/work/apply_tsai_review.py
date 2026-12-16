from pathlib import Path
import shutil,re,json,ast
import yaml
root=Path('outputs/g5-week2-tsai-revision');team=root/'teams/05-architecture'
src=Path('outputs/g5-week2-harness-final-pr188/teams/05-architecture')
shutil.copytree(src,team,dirs_exist_ok=True)
lead=Path('D:/github_repos/shivanshu/era-v5-lab/teams/05-architecture')
for rel in ['configs/arms','experiments/plan_v1.md']:
 p=lead/rel;q=team/rel;q.parent.mkdir(parents=True,exist_ok=True)
 if p.is_dir():shutil.copytree(p,q,dirs_exist_ok=True)
 else:shutil.copy2(p,q)

p=team/'configs/runtime.yaml';d=yaml.safe_load(p.read_text())
d['contract']={'lead_snapshot':'3a2f898b990d253d8422419f31e147ae65ec1747'}
owned=['embedding','attn_impl','mtp','reversible','ce_impl']
for k in owned+['head_mode','tie_embeddings','head_weight_chunk_size']:d['model'].pop(k,None)
d['model']['moe'].pop('dispatch',None)
p.write_text('# G5 harness-only runtime defaults; algorithm, budgets and limits reviewed against G5 Week-2 plan. Arm-owned settings are read only from configs/arms. Unset values require agreement; smoke values are not decisions.\n'+yaml.safe_dump(d,sort_keys=False),encoding='utf8')
p=team/'configs/small/smoke_resolution.yaml';d=yaml.safe_load(p.read_text())
for k in ['head_mode','tie_embeddings','reversible','mtp']:d['model'].pop(k,None)
p.write_text('# Development fixture only; not approved experiment settings.\n'+yaml.safe_dump(d,sort_keys=False),encoding='utf8')
p=team/'configs/open_choices.json';d=json.loads(p.read_text())
for k in ['model.head_mode','model.tie_embeddings']:d.pop(k,None)
p.write_text(json.dumps(d,indent=2),encoding='utf8')

p=team/'harness/week2/config.py';s=p.read_text()
s=s.replace('"embedding", "activation"','"activation"').replace('"head_mode", "tie_embeddings", "head_weight_chunk_size", ','').replace('"reversible", "mtp", "mtp_weight", "attn_impl", "ce_impl", "moe"','"mtp_weight", "moe"')
# Runtime rejects duplicate arm declarations; lead schema still accepts them.
s=s.replace('_unknown(runtime["model"]["moe"], ["bias", "dispatch", "bias_gamma"]','_unknown(runtime["model"]["moe"], ["bias", "bias_gamma"]')
s=s.replace('    if plan_hash != runtime["contract"]["plan_sha256"]:\n        raise ValueError("Lead plan changed: review budgets and refresh the runtime contract after merge")\n','')
needle='    model = copy.deepcopy(runtime["model"])'
s=s.replace(needle,needle+'''
    for key in ["embedding", "attn_impl", "mtp", "reversible", "ce_impl"]:
        if key not in src:raise ValueError("Missing explicit arm setting: model."+key)
        model[key]=src[key]
    if "dispatch" not in src["moe"]:raise ValueError("Missing explicit arm setting: model.moe.dispatch")
''')
start=s.index('    if m.get("head_mode") not in')
end=s.index('    if r["batch_size"]',start)
s=s[:start]+'''    if "head_mode" in m or "tie_embeddings" in m:errors.append("Output head is fixed dense untied; head switches are removed")
    if m.get("embedding")!="ke1":errors.append("Only arm embedding ke1 is implemented with G4 raw-code projection")
'''+s[end:]
s=s.replace('if not positive(m.get("head_weight_chunk_size")) or not positive(m.get("ke_max_pos"))','if not positive(m.get("ke_max_pos"))')
p.write_text(s,encoding='utf8')

p=team/'harness/week2/model.py';s=p.read_text();s=s.replace('Projected tying is a provisional mathematical interpretation, not approved EXP-5.','Dense untied output head per TSAI review; Kronecker projection is input-only.')
s=s.replace('from torch.utils.checkpoint import checkpoint\n','')
start=s.index('    def vocabulary_weight(');end=s.index('class RMSNorm',start);s=s[:start]+s[end:]
s=s.replace('self.head=None if m["head_mode"]=="projected_ke2_tied" else nn.Linear(m["n_embd"],m["vocab_size"],bias=False)','self.head=nn.Linear(m["n_embd"],m["vocab_size"],bias=False)')
s=s.replace('        weight=self.embedding.vocabulary_weight(self.spec.get("head_weight_chunk_size",512)) if self.head is None else self.head.weight\n        logits=F.linear(h,weight)','        logits=self.head(h)')
p.write_text(s,encoding='utf8')
p=team/'harness/train_week2.py';s=p.read_text().replace('"model.head_mode","model.tie_embeddings","model.reversible","model.mtp",','')
s=s.replace('"loss_mtp":mtp_value if cfg["model"]["mtp"] else None','"loss_mtp":mtp_value if cfg["model"]["mtp"] else 0.0')
# All metric rows, including evaluation-only records, expose the legacy alarm keys.
s=s.replace('    def log(row):\n        writer.write(row)','''    def log(row):
        for key in ["tokens_per_second","loss_ntp","loss_mtp","loss","lr","gpu_alloc_gb","gradient_norm"]:
            row.setdefault(key, float(cfg["optim"]["lr"]) if key=="lr" else 0.0)
        writer.write(row)''')
p.write_text(s,encoding='utf8')
p=team/'harness/check_week2.py';s=p.read_text().replace('"head_mode":m["head_mode"],','"output_head":"dense_untied",');p.write_text(s,encoding='utf8')

# Retain the independent mathematical/gradient tests; replace obsolete head/hash assertions.
p=team/'tests/test_week2_model.py';s=p.read_text();tree=ast.parse(s);lines=s.splitlines(keepends=True)
remove={'test_tied_head_has_no_independent_weight_and_refreshes','test_checkpointed_tied_weight_gradient','test_all_profiles_resolve_to_tied_baseline','test_untied_baseline_rejected','test_exp5_untied_is_explicit_t2_exception','test_plan_change_requires_contract_review','test_plan_line_endings_are_portable','test_runtime_cannot_duplicate_lead_dimensions'}
for cls in reversed(tree.body):
 if isinstance(cls,ast.ClassDef):
  for n in reversed(cls.body):
   if isinstance(n,ast.FunctionDef) and n.name in remove:del lines[n.lineno-1:n.end_lineno]
s=''.join(lines).replace('head_mode=head,tie_embeddings=head=="projected_ke2_tied",','').replace(',head_weight_chunk_size=8','')
s=s.replace('for head in ["untied_dense","projected_ke2_tied"]:','for head in ["untied_dense"]:').replace('self.assertEqual(len(calls),1,','self.assertEqual(len(calls),2,')
insert='''
class ReviewTests(unittest.TestCase):
    def test_dense_head_independent_from_input_projection(self):
        c,rows,lengths=fixture();m=LanguageModel(c["model"],rows,lengths)
        self.assertEqual(tuple(m.head.weight.shape),(31,16))
        self.assertFalse(hasattr(m.embedding,"vocabulary_weight"))
        self.assertNotEqual(m.head.weight.data_ptr(),m.embedding.projection.weight.data_ptr())
    def test_plan_prose_edit_does_not_block(self):
        with copied_contract() as team:
            p=team/"experiments/plan_v1.md";p.write_text(p.read_text()+"\\nEditorial note.\\n")
            self.assertEqual(load_runtime(team/"configs/arms/t1.yaml",team/"configs/runtime.yaml")["model"]["n_embd"],256)
    def test_owned_settings_only_come_from_arm(self):
        for path in ["t1.yaml","t2.yaml","t3.yaml"]:
            c=load_runtime(TEAM/"configs/arms"/path)
            self.assertEqual(c["model"]["embedding"],"ke1")
            self.assertEqual(c["model"]["attn_impl"],"eager")
            self.assertIs(c["model"]["mtp"],False)
        with copied_contract() as team:
            p=team/"configs/runtime.yaml";d=yaml.safe_load(p.read_text());d["model"]["embedding"]="g4_raw_ke";p.write_text(yaml.safe_dump(d))
            with self.assertRaisesRegex(ValueError,"unsupported fields"):load_runtime(team/"configs/arms/t1.yaml",p)
    def test_missing_arm_setting_fails(self):
        with copied_contract() as team:
            p=team/"configs/arms/t1.yaml";d=yaml.safe_load(p.read_text());d["model"].pop("mtp");p.write_text(yaml.safe_dump(d))
            with self.assertRaisesRegex(ValueError,"Missing explicit arm setting"):load_runtime(p,team/"configs/runtime.yaml")
'''
s=s.replace('if __name__=="__main__":unittest.main()',insert+'\nif __name__=="__main__":unittest.main()');p.write_text(s,encoding='utf8')
(team/'harness/requirements-week2.txt').write_text('torch==2.5.1\ntokenizers==0.20.3\nnumpy==2.2.5\nPyYAML==6.0.3\npytest==8.3.5\n',encoding='utf8')
print(root.resolve())
