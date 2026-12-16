import json
from pathlib import Path

repo = Path(__file__).parent / 'kas-validation'
root = Path(__file__).parent / 'kas-validation-evidence'
root.mkdir(exist_ok=True)
(root / 't2-cuda-bf16.yaml').write_text(
    f'inherit: {json.dumps(str(repo / "teams/05-architecture/configs/arms/dryrun2.yaml"))}\n'
    'intended:\n  arm: kas-t2-cuda-validation\n  comparison_final: false\n'
    'model:\n  block_size: 32\n'
    'run:\n  batch_size: 2\n  dtype: bf16\n  steps: 3\n  max_time_min: 15\n',
    encoding='utf8',
)
for name, sentence in (
    ('train', 'A blue bird follows the river while a small boat waits beside the bridge. '),
    ('heldout', 'The quiet library keeps books about mountains and distant planets on wooden shelves. '),
):
    rows = [{'id': f'synthetic-{name}-{i}', 'text': sentence * 12 + f'Example {i}.'} for i in range(4)]
    (root / f'{name}.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf8')
print(root)
