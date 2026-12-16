import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('bootstrap', ROOT/'outputs/kaggle_bootstrap.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

def fixture(path):
    path.mkdir(parents=True)
    for name, value in [('source-manifest.json', json.dumps({'schema':'g5-kaggle-package/1'})),
                        ('study-plan.json', '{}'), ('verify_package.py', 'pass')]:
        (path/name).write_text(value)

class InputTests(unittest.TestCase):
    def test_extracted_and_existing_resume(self):
        with tempfile.TemporaryDirectory() as t:
            base=Path(t);inputs=base/'input';fixture(inputs/'dataset/g5-growth')
            root=base/'working/g5-growth'
            self.assertEqual(module.prepare_input(inputs,root),root)
            (root/'checkpoint').write_text('keep')
            module.prepare_input(inputs,root)
            self.assertEqual((root/'checkpoint').read_text(),'keep')

    def test_renamed_zip(self):
        with tempfile.TemporaryDirectory() as t:
            base=Path(t);fixture(base/'source/g5-growth');inputs=base/'input';inputs.mkdir()
            with zipfile.ZipFile(inputs/'renamed-upload.zip','w') as z:
                for p in (base/'source').rglob('*'):
                    if p.is_file():z.write(p,p.relative_to(base/'source'))
            root=module.prepare_input(inputs,base/'working/g5-growth')
            self.assertTrue((root/'study-plan.json').is_file())

    def test_missing_and_duplicate_inputs_explain_paths(self):
        with tempfile.TemporaryDirectory() as t:
            base=Path(t);inputs=base/'input';inputs.mkdir()
            with self.assertRaisesRegex(RuntimeError,'found 0'):module.prepare_input(inputs,base/'working/g5-growth')
            fixture(inputs/'one');fixture(inputs/'two')
            with self.assertRaisesRegex(RuntimeError,'found 2'):module.prepare_input(inputs,base/'working/g5-growth')

    def test_partial_working_directory_is_preserved(self):
        with tempfile.TemporaryDirectory() as t:
            base=Path(t);root=base/'working';root.mkdir();(root/'checkpoint').write_text('keep')
            with self.assertRaisesRegex(RuntimeError,'not a complete'):module.prepare_input(base/'input',root)
            self.assertEqual((root/'checkpoint').read_text(),'keep')

if __name__=='__main__':unittest.main()
