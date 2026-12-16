from pathlib import Path
p=Path('outputs/g5-week2-harness-on-lead/teams/05-architecture/tests/test_week2_model.py')
s=p.read_text().replace('import json\n','import json\nimport shutil\nimport tempfile\nfrom contextlib import contextmanager\nimport yaml\n')
s=s.replace('load,merge,validate,apply_arm','load,load_runtime,merge,validate')
s=s.replace('load(TEAM/"configs/week2/t1.yaml")','load_runtime(TEAM/"configs/arms/t1.yaml")')
s=s[:s.index('class ConfigTests(unittest.TestCase):')]+'''@contextmanager
def copied_contract():
    with tempfile.TemporaryDirectory() as tmp:
        team=Path(tmp)/"teams/05-architecture"
        shutil.copytree(TEAM/"configs/arms",team/"configs/arms")
        shutil.copytree(TEAM/"configs/week2",team/"configs/week2")
        (team/"experiments").mkdir()
        shutil.copy2(TEAM/"experiments/plan_v1.md",team/"experiments/plan_v1.md")
        yield team

class ConfigTests(unittest.TestCase):
    def resolved(self,path="t1.yaml",team=TEAM):
        c=load_runtime(team/"configs/arms"/path,team/"configs/week2/runtime.yaml")
        c=merge(c,load(team/"configs/week2/smoke_resolution.yaml"));c["optim"]["lr"]=1e-3
        return c
    def test_open_choice_metadata_matches_current_schema(self):
        metadata=json.loads((TEAM/"configs/week2/open_choices.json").read_text())
        config=load_runtime(TEAM/"configs/arms/t1.yaml")
        for path in metadata:
            node=config
            for component in path.split("."):
                self.assertIn(component,node,path);node=node[component]
        self.assertEqual(metadata["evaluation.boundary_policy"]["supported"],[config["evaluation"]["boundary_policy"]])
    def test_all_profiles_resolve_to_tied_baseline(self):
        for name in ["t1","t2","t3"]:
            c=self.resolved(name+".yaml")
            self.assertIs(c["model"]["tie_embeddings"],True)
            self.assertEqual(c["model"]["head_mode"],"projected_ke2_tied")
            self.assertEqual(validate(c),[])
    def test_untied_baseline_rejected(self):
        c,_,_=fixture(head="untied_dense")
        self.assertTrue(any("baseline requires tied" in e for e in validate(c)))
    def test_exp5_untied_is_explicit_t2_exception(self):
        c=self.resolved("t2.yaml");c["intended"]["experiment"]="EXP-5"
        c["model"].update(head_mode="untied_dense",tie_embeddings=False)
        self.assertEqual(validate(c),[])
        c["intended"]["profile"]="T1"
        self.assertTrue(any("baseline requires tied" in e for e in validate(c)))
    def test_unresolved_baseline_rejected(self):
        self.assertTrue(validate(load_runtime(TEAM/"configs/arms/t1.yaml")))
    def test_all_five_lead_lr_arms(self):
        for filename,expected in [("lr_1e-4.yaml",1e-4),("lr_3e-4.yaml",3e-4),("lr_1e-3.yaml",1e-3),("lr_3e-3.yaml",3e-3),("lr_1e-2.yaml",1e-2)]:
            c=load_runtime(TEAM/"configs/arms/exp1"/filename)
            self.assertEqual(c["optim"]["lr"],expected);self.assertEqual(c["model"]["moe"]["ffn_hidden"],512)
    def test_lead_expert_override_preserves_shared_topk(self):
        c=load_runtime(TEAM/"configs/arms/exp3_experts_32.yaml")
        self.assertEqual((c["model"]["moe"]["num_experts"],c["model"]["moe"]["num_shared"],c["model"]["moe"]["top_k"],c["model"]["moe"]["ffn_hidden"]),(32,1,2,768))
        c=load_runtime(TEAM/"configs/arms/exp3_shared_0.yaml")
        self.assertEqual((c["model"]["moe"]["num_experts"],c["model"]["moe"]["num_shared"]),(16,0))
    def test_resolution_cannot_change_sizes(self):
        with self.assertRaises(ValueError):apply_resolution(self.resolved(),{"model":{"n_embd":128}})
    def test_muon_not_silently_adamw(self):
        c=self.resolved("exp2_muon.yaml")
        self.assertEqual(c["optim"]["name"],"muon")
        self.assertTrue(any("Muon" in e for e in validate(c)))
    def test_instructor_dimensions_and_lead_budgets(self):
        for name,w,l,h,kv,e,ffn,ctx,steps in [("t1",256,6,4,2,8,512,1024,245),("t2",512,8,8,2,16,768,2048,1221),("t3",640,10,10,2,16,896,2048,1221)]:
            c=load_runtime(TEAM/f"configs/arms/{name}.yaml");m=c["model"]
            self.assertEqual((m["n_embd"],m["n_layer"],m["n_head"],m["n_kv_head"],m["moe"]["num_experts"],m["moe"]["ffn_hidden"],m["block_size"]),(w,l,h,kv,e,ffn,ctx))
            self.assertEqual(c["run"]["steps"],steps)
    def test_canonical_lead_edit_changes_runtime(self):
        with copied_contract() as team:
            p=team/"configs/arms/t1.yaml";d=load(p) if False else yaml.safe_load(p.read_text())
            d["model"]["n_layer"]=7;p.write_text(yaml.safe_dump(d))
            self.assertEqual(self.resolved(team=team)["model"]["n_layer"],7)
    def test_g6_default_changes_cannot_move_native_model(self):
        with copied_contract() as team:
            before=self.resolved(team=team)
            p=team.parent/"06-performance/configs/base.yaml";p.parent.mkdir(parents=True)
            p.write_text("model: {n_embd: 999, reversible: true}\\noptim: {lr: 7.0}\\n")
            self.assertEqual(before,self.resolved(team=team))
    def test_absolute_width_required_no_ratio_fallback(self):
        with copied_contract() as team:
            p=team/"configs/arms/t1.yaml";d=yaml.safe_load(p.read_text());d["intended"].pop("instructor_expert_ffn");p.write_text(yaml.safe_dump(d))
            with self.assertRaisesRegex(ValueError,"absolute expert width"):self.resolved(team=team)
    def test_new_absolute_width_key_is_supported(self):
        with copied_contract() as team:
            p=team/"configs/arms/t2.yaml";d=yaml.safe_load(p.read_text());d["model"]["moe"]["ffn_hidden"]=768;p.write_text(yaml.safe_dump(d))
            c=self.resolved("t2.yaml",team)
            self.assertEqual(c["provenance"]["expert_width_source"],"model.moe.ffn_hidden")
    def test_conflicting_widths_rejected(self):
        with copied_contract() as team:
            p=team/"configs/arms/t2.yaml";d=yaml.safe_load(p.read_text());d["model"]["moe"]["ffn_hidden"]=1024;p.write_text(yaml.safe_dump(d))
            with self.assertRaisesRegex(ValueError,"disagrees"):self.resolved("t2.yaml",team)
    def test_plan_change_requires_contract_review(self):
        with copied_contract() as team:
            p=team/"experiments/plan_v1.md";p.write_bytes(p.read_bytes()+b"\\n")
            with self.assertRaisesRegex(ValueError,"plan changed"):self.resolved(team=team)
    def test_runtime_cannot_duplicate_lead_dimensions(self):
        with copied_contract() as team:
            p=team/"configs/week2/runtime.yaml";d=yaml.safe_load(p.read_text());d["model"]["n_embd"]=128;p.write_text(yaml.safe_dump(d))
            with self.assertRaisesRegex(ValueError,"unsupported fields"):self.resolved(team=team)
    def test_unknown_lead_field_fails_instead_of_being_ignored(self):
        with copied_contract() as team:
            p=team/"configs/arms/t1.yaml";d=yaml.safe_load(p.read_text());d["model"]["unsupported_attention"]=True;p.write_text(yaml.safe_dump(d))
            with self.assertRaisesRegex(ValueError,"unsupported fields"):self.resolved(team=team)

if __name__=="__main__":unittest.main()
'''
s=s.replace('d=load(p) if False else yaml.safe_load(p.read_text())','d=yaml.safe_load(p.read_text())')
p.write_text(s,encoding='utf8')
print('Tests now exercise the canonical lead arm adapter and inherited-default isolation')
