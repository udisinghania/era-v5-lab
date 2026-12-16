from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[1]
p=Path('D:/github_repos/era-v5-lab/teams/05-architecture/tests/test_week2_kas_terms.py')
old=p.read_text(encoding='utf8')
start=old.index('        for sgd in (False, True):',old.index('    def test_confirmed_parameter_names_are_grouped_with_the_output_head'))
end=old.find('\n    def ',start)
if end<0:end=old.find('\n\nif __name__',start)
if end<0:end=len(old)
replacement='''        cfg["optim"]["head_sgd"] = False
        optimizers = build_optimizer(model, cfg["optim"])
        owners = {id(p): name for name, opt in optimizers.named
                  for group in opt.param_groups for p in group["params"]}
        self.assertEqual(owners[id(model.head.weight)], "muon")
        self.assertEqual(owners[id(model.head.tok_u)], "muon")
        self.assertEqual(owners[id(model.head.unigram)], "adamw")
        if model.head.bias is not None:
            self.assertEqual(owners[id(model.head.bias)], "adamw")
        cfg["optim"]["head_sgd"] = True
        with self.assertRaisesRegex(ValueError, "head_sgd"):
            build_optimizer(model, cfg["optim"])
'''
(ROOT/'outputs/897-kas-terms-test-before.py').write_text(old,encoding='utf8')
p.write_text(old[:start]+replacement+old[end:],encoding='utf8')
print('Updated obsolete head-group test to the TSAI shape-based policy.')
