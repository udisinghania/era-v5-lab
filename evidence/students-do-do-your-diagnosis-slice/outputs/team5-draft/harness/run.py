"""Team 5 REVIEW DRAFT. Requires torch and PyYAML; pin versions before handoff.
Run from team5-draft:
 python harness/run.py --config configs/config_v0.yaml --out runs/a
 python harness/run.py --config configs/config_v0.yaml --out runs/b --compare runs/a
Synthetic repeatability test only. KE2, validation and Team 8 integration pending.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
import yaml
from torch import nn

class TinyLM(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c['hidden_dim']
        self.embedding = nn.Embedding(c['vocab_size'], d)
        self.positions = nn.Embedding(c['context_length'], d)
        self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(
            d, c['heads'], dim_feedforward=4*d, dropout=0.0,
            activation='gelu', batch_first=True, norm_first=True)
            for _ in range(c['layers'])])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, c['vocab_size'], bias=False)

    def forward(self, ids):
        n = ids.shape[1]
        x = self.embedding(ids) + self.positions(torch.arange(n, device=ids.device))
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool, device=ids.device), diagonal=1)
        for block in self.blocks:
            x = block(x, src_mask=mask)
        return self.head(self.norm(x))

def emit_metric(handle, record):
    # Connection point for Team 8; API and ten-step flushing still to be agreed.
    handle.write(json.dumps(record) + '\n')
    handle.flush()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--compare', help='Previous run directory')
    args = parser.parse_args()
    raw = Path(args.config).read_bytes()
    entries = yaml.safe_load(raw)
    if not all(isinstance(v, dict) and 'default' in v and v.get('source') for v in entries.values()):
        raise ValueError('Every setting needs default and source')
    c = {k: v['default'] for k, v in entries.items()}
    if c['embedding_type'] != 'standard' or c['data_mode'] != 'synthetic':
        raise ValueError('Only standard embedding and synthetic data implemented in draft')
    for key in ('vocab_size','hidden_dim','layers','heads','context_length','batch_size','steps'):
        if not isinstance(c[key], int) or c[key] <= 0:
            raise ValueError(f'{key} must be positive integer')
    if c['hidden_dim'] % c['heads']:
        raise ValueError('heads must divide hidden_dim')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(c['seed'])
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(c['device'])
    model = TinyLM(c).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=c['learning_rate'], weight_decay=0.01)
    generator = torch.Generator().manual_seed(c['seed'])
    data = torch.randint(c['vocab_size'], (c['steps'], c['batch_size'], c['context_length']+1), generator=generator)
    manifest = dict(config=c, config_hash=hashlib.sha256(raw).hexdigest(),
        harness_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        data_hash=hashlib.sha256(data.numpy().tobytes()).hexdigest(),
        torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
        device=str(device), gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None)
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    losses = []
    with (out/'metrics.jsonl').open('w', encoding='utf-8') as handle:
        for step, batch in enumerate(data, 1):
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch[:, :-1])
            loss = nn.functional.cross_entropy(logits.reshape(-1,c['vocab_size']), batch[:,1:].reshape(-1))
            if not torch.isfinite(loss).item():
                raise RuntimeError(f'Non-finite loss at step {step}')
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            emit_metric(handle, dict(step=step, train_loss=loss.item(), learning_rate=c['learning_rate']))
    (out/'losses.json').write_text(json.dumps(losses), encoding='utf-8')
    if args.compare:
        previous = Path(args.compare)
        if json.loads((previous/'manifest.json').read_text(encoding='utf-8')) != manifest:
            raise RuntimeError('Recorded setups differ; cannot assert reproducibility')
        match = json.loads((previous/'losses.json').read_text(encoding='utf-8')) == losses
        (out/'comparison.json').write_text(json.dumps({'exact_loss_match':match}), encoding='utf-8')
        if not match:
            raise RuntimeError('Loss sequences differ')
        print('PASS: every step loss matches exactly')
    print(f'Synthetic run complete: {out}')

if __name__ == '__main__':
    main()
