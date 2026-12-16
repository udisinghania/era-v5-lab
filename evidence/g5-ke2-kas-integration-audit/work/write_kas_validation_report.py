import hashlib
import json
from pathlib import Path

work = Path(__file__).parent
repo = work/'kas-validation'
evidence = work/'kas-validation-evidence'
run = evidence/'cuda-after-nccl-fix'
cli = json.loads((run/'cuda-cli-report.json').read_text())
exchange = json.loads((run/'safetensors-report.json').read_text())
files = [
    'teams/05-architecture/configs/arms/kas_v2_cuda_validation.yaml',
    'teams/05-architecture/harness/save_hidden_vectors.py',
    'teams/05-architecture/tests/test_week2_kas_cuda.py',
    'teams/05-architecture/tests/test_week2_kas_consumers.py',
    'teams/05-architecture/tests/test_week2_save_hidden_vectors.py',
    'teams/07-infrastructure/ckpt/ckpt.py',
    'teams/07-infrastructure/ckpt/test_provenance.py',
]
report = {
    'date_ist':'2026-11-24', 'base_commit':cli['base_commit'],
    'scope':'Local bounded integration validation; not a quality result or full Dry Run 2',
    'environment':{k:cli[k] for k in ('torch','cuda','gpu','capability','bf16_supported')},
    'validation_arm':'teams/05-architecture/configs/arms/kas_v2_cuda_validation.yaml',
    'shape':{'parameters':cli['parameters'],'vocab_size':131072,'n_layer':8,'n_embd':512,
             'routed_experts':16,'shared_experts':1,'expert_ffn':768,'context':32,
             'batch_size':2,'micro_batch_size':1,'steps':3,'tst':False,'head_sgd':False},
    'optimizer_parameters':{'muon':165740544,'adamw':10658337},
    'fixes':[
        'Hidden-vector CLI selects tokenizer identity from the saved manifest, reports the actual 2048 codec width and identifies KAS head inputs; retains the legacy top1 field.',
        'Checkpoint environment metadata queries NCCL only when its backend is available. Single-process Windows CUDA no longer crashes; existing NCCL version reporting is retained.',
    ],
    'tests':{
        'g5_full_cuda':{'passed':282,'failed':0},
        'g7_provenance':{'passed':12,'legacy_restore_case':'Initial missing kronecker-embeddings dependency was installed; direct recheck then confirmed the legacy job requires torch >=2.14.1. Not qualified on the G5 2.5.1 runtime.'},
        'cuda_focused':{'passed':4,'scope':'Three GPU tests and one configuration test'},
        'g8_g9_subset':{'passed':115,'skipped':3,'excluded_module':'test_lm_eval_lab.py requires absent lm_eval; two scorer modules require torch >=2.14.1; one watcher case needs POSIX process groups.'},
        'g10_core_subset':{'passed':19,'skipped':1,'deselected':3,'scope':'Input/head adapters, including actual KAS model; SFT cases requiring the Windows-unavailable resource module excluded.'},
        'additional_environment_limits':'Initial G10/G12 broader run had three Windows resource import failures and eighteen transformers/huggingface_hub dependency failures; these are not a qualified full export/SFT run.',
    },
    'cuda_cli':{'passed':cli['passed'],'runs':[{'name':r['name'],'exit_code':r['exit_code']} for r in cli['runs']],
                'checks':cli['checks']},
    'safetensors_exchange':exchange,
    'hidden_vector_cli':{'passed':True,'shape':[8,512],'device':'cuda','autocast':'bf16',
                         'head_mode':'kas_v2','ke2_code_dim':2048},
    'g12_existing_exporter':json.loads((evidence/'g12-compatibility.json').read_text()),
    'remaining':[
        'Full production-context/batch, staged-data, long-running Dry Run 2 evidence on the job host.',
        'Team 9 full watcher/benchmark scoring with its supported runtime and lm_eval dependencies.',
        'Team 12 KAS-aware folded HF export, including unigram output bias and router-bias compatibility.',
        'Team 7 review of the narrow Windows CUDA/NCCL metadata change; legacy restore-job validation on its supported runtime.',
    ],
    'cache_boundary':'p1536 is a normalizing tokenizer: retain the existing G5_DOCUMENT_CACHE_DIR refusal; numeric cache support is not extended here.',
    'reproduce_tests':[
        'python -m pytest -q teams/05-architecture',
        'python -m pytest -q teams/07-infrastructure/ckpt/test_provenance.py -k "not restore_test_entry_point"',
        'python -m pytest -q teams/05-architecture/tests/test_week2_kas_cuda.py',
    ],
    'reproduction_notes':'Use the pinned CUDA build, set ERA_P1536_TOKENIZER to the verified release, PYTHONDONTWRITEBYTECODE=1, OMP_NUM_THREADS=1, and CUBLAS_WORKSPACE_CONFIG=:4096:8. Run the CUDA validation arm with synthetic disjoint JSONL train/heldout files in --smoke mode. Compare an uninterrupted three-step run against --checkpoint-at-start --stop-after 1 followed by --resume-committed, using the same run ID/store for the interrupted pair.',
    'synthetic_inputs_sha256':{name:hashlib.sha256((run/name).read_bytes()).hexdigest() for name in ('train.jsonl','heldout.jsonl')},
    'tested_worktree_file_sha256':{name:hashlib.sha256((repo/name).read_bytes()).hexdigest() for name in files},
    'hash_note':'File hashes identify tested worktree bytes before commit; platform checkout newline conversion may alter byte hashes.',
}
destination = repo/'teams/05-architecture/jobs/evidence/2026-11-24-kas-cuda/validation.json'
destination.parent.mkdir(parents=True, exist_ok=True)
destination.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
print(destination)
