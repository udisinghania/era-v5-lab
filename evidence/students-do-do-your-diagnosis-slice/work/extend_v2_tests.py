import pathlib
p=pathlib.Path('outputs/team5-week1-audited-v2/teams/05-architecture/tests/test_config.py');s=p.read_text(encoding='utf8');s=s.replace("    def test_missing_source(self)",'''    def test_zero3_router_guard(self):self.assertTrue(self.mutated(['distributed','keep_router_in_fp32_under_zero'],False)+self.mutated(['distributed','zero_stage'],2))
    def test_invalid_curriculum_fraction(self):self.assertTrue(self.mutated(['data_curriculum','stage_1_warmup','step_fraction'],0.5))
    def test_decreasing_context(self):self.assertTrue(self.mutated(['data_curriculum','stage_1_warmup','seq_len'],128))
    def test_decreasing_theta(self):self.assertTrue(self.mutated(['data_curriculum','stage_1_warmup','rope_theta'],10000000))
    def test_increasing_aux(self):self.assertTrue(self.mutated(['data_curriculum','stage_3_anneal','moe_aux_loss_coeff'],1.0))
    def test_unknown_tap(self):self.assertTrue(self.mutated(['explainability','sae_tap_points'],['unknown']))
    def test_invalid_probe_k(self):self.assertTrue(self.mutated(['explainability','sae_probe','top_k'],65))
    def test_overlap_rejected(self):self.assertTrue(self.mutated(['distributed','overlap_comm'],True))
    def test_missing_source(self)''')
# The stage-0 router guard is a production constraint too: verify explicit stage 3 with false pin below in separate tests.
s=s.replace("def test_zero3_router_guard(self):self.assertTrue(self.mutated(['distributed','keep_router_in_fp32_under_zero'],False)+self.mutated(['distributed','zero_stage'],2))", "def test_invalid_zero_stage(self):self.assertTrue(self.mutated(['distributed','zero_stage'],2))")
p.write_text(s,encoding='utf8')
