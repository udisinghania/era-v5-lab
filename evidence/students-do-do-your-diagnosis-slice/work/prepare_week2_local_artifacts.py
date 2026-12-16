from pathlib import Path
import sys,importlib.util,json
root=Path('outputs/g5-week2-harness').resolve();out=root/'local_artifacts';source=Path('D:/github_repos/shivanshu/era-v5-lab')
spec=importlib.util.spec_from_file_location('g3_build',source/'teams/03-tokenizer/v0/build_v0.py');g3=importlib.util.module_from_spec(spec);spec.loader.exec_module(g3)
g3.main(str(Path('outputs/team5-master-review/teams/05-architecture/assets/tokenizer.json').resolve()),str(out/'tokenizer_v0.json'))
sys.path.insert(0,str(source/'teams/04-ke2/src'))
from ke2.tokenizer import load_tokenizer
from ke2.tables import build_raw_table
bundle=load_tokenizer(str(out/'tokenizer_v0.json'))
table=build_raw_table(bundle,32)
digest=table.save(out/'raw_table_v0_P32.npz')
(out/'artifact_build.json').write_text(json.dumps({'g3_builder':'teams/03-tokenizer/v0/build_v0.py','g4_builder':'ke2.tables.build_raw_table','source_commit':'5730f97','tokenizer_sha256':bundle.sha256,'table_content_sha256':digest,'note':'Locally reproduced with provider builders, not a new G4-issued artifact or approval'},indent=2),encoding='utf8')
print(digest)
