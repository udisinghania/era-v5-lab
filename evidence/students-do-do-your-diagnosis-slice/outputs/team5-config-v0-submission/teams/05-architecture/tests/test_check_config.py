"""Checker contract tests; no model, CUDA, data loading or training."""
import importlib.util
import pathlib
import unittest
ROOT=pathlib.Path(__file__).resolve().parents[3]
path=ROOT/'teams/05-architecture/harness/check_config.py'
spec=importlib.util.spec_from_file_location('check_config',path)
checker=importlib.util.module_from_spec(spec);spec.loader.exec_module(checker)

class CheckerTests(unittest.TestCase):
    def issues(self,text):return {r['setting']:r['issues'] for r in checker.audit_text(text)}
    def test_value_and_source(self):self.assertEqual(self.issues('seed: 42 # source: Team 5 decision\n'),{'seed':[]})
    def test_missing_source(self):self.assertEqual(self.issues('seed: 42\n')['seed'],['MISSING_SOURCE'])
    def test_missing_value(self):self.assertEqual(self.issues('width: null # source: TSAI 31 Oct\n')['width'],['MISSING_VALUE'])
    def test_missing_both(self):self.assertEqual(self.issues('width:\n')['width'],['MISSING_VALUE','MISSING_SOURCE'])
    def test_false_zero_are_values(self):self.assertEqual(self.issues('dropout: 0 # source: choice\nflag: false # source: choice\n'),{'dropout':[],'flag':[]})
    def test_quoted_hash_is_not_comment(self):self.assertEqual(self.issues('label: "x # source: fake"\n')['label'],['MISSING_SOURCE'])
    def test_nested(self):self.assertEqual(self.issues('model:\n  width: null # source: pending\n')['model.width'],['MISSING_VALUE'])
    def test_empty_source(self):self.assertEqual(self.issues('seed: 42 # source: \n')['seed'],['MISSING_SOURCE'])
    def test_empty_value(self):self.assertEqual(self.issues('name: "" # source: pending\n')['name'],['MISSING_VALUE'])
    def test_list(self):self.assertEqual(self.issues('betas: [0.9, 0.999] # source: example\n')['betas'],[])
    def test_null_list_entry(self):self.assertEqual(self.issues('list: [1, null] # source: example\n')['list'],['MISSING_VALUE'])
    def test_duplicate_rejected(self):
        with self.assertRaises(ValueError):checker.audit_text('seed: 1\nseed: 2\n')
    def test_recursive_alias_rejected(self):
        with self.assertRaises(ValueError):checker.audit_text('x: &x\n  y: *x\n')
    def test_submission_sources_and_open_sizes(self):
        rows=checker.audit_text((ROOT/'teams/05-architecture/configs/config_v0.yaml').read_text(encoding='utf-8-sig'))
        self.assertTrue(all('MISSING_SOURCE' not in r['issues'] for r in rows))
        missing={r['setting'] for r in rows if 'MISSING_VALUE' in r['issues']}
        self.assertEqual(missing,{'model.vocab_size','model.pos_dim','model.hidden_size','model.layers','model.heads','model.experts','model.top_k','model.intermediate_size','model.context_length'})
        self.assertFalse(any('V4' in r['source'] for r in rows))

    def test_filled_tiny_control(self):
        rows=checker.audit_text((ROOT/'teams/05-architecture/configs/tiny_v0.yaml').read_text())
        self.assertFalse(any(row['issues'] for row in rows))
        import yaml
        self.assertEqual(yaml.safe_load((ROOT/'teams/05-architecture/configs/tiny_v0.yaml').read_text())['training']['seed'],1234)

if __name__=='__main__':unittest.main(verbosity=2)
