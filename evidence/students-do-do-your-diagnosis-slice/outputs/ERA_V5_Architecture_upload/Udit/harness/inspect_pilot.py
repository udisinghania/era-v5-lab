"""Instantiate/count the actual pilot; optionally validate a bounded real-data slice. No training."""
import argparse, json, pathlib, tempfile, torch
from check_config import ROOT, load_config
from input_utils import LocalCorpus, CorpusWindows, sha256
from model import Model


def main():
    p=argparse.ArgumentParser(); p.add_argument('--override',default=ROOT/'configs/kaggle_100m.yaml')
    p.add_argument('--tokenizer',default=ROOT/'assets/tokenizer.json'); p.add_argument('--data-path')
    p.add_argument('--validation-data-path'); p.add_argument('--out'); a=p.parse_args()
    c,errors=load_config(ROOT/'configs/config_v0.yaml',a.override)
    if errors: raise ValueError('\n'.join(errors))
    if sha256(a.tokenizer)!=c['tokenizer']['sha256']: raise ValueError('Tokenizer fingerprint mismatch')
    torch.set_num_threads(1); torch.manual_seed(1234)
    model=Model(c,a.tokenizer); parts={}
    for name,param in model.named_parameters():
        part='kronecker_embedding' if name.startswith('embedding.') else 'output_head' if name.startswith('head.') else 'transformer_body'
        parts[part]=parts.get(part,0)+param.numel()
    report=dict(parameters=sum(parts.values()),parts=parts,config_errors=0,training_started=False,
                torch=str(torch.__version__),tokenizer_sha256=sha256(a.tokenizer),
                fp32_parameter_bytes=sum(parts.values())*4,
                note='Replicated DDP holds the full model on each GPU; memory figure excludes gradients, optimizer, activations and buffers')
    if a.data_path:
        docs=[]
        for path in [a.data_path,a.validation_data_path]:
            if path is None: continue
            with tempfile.TemporaryDirectory() as temp:
                corpus=LocalCorpus(a.tokenizer,temp)
                try:
                    corpus.load(path,64); corpus.finish(); windows=CorpusWindows(corpus,list(range(len(corpus.docs))),c['training']['sequence_length'])
                    docs.append({d[2] for d in corpus.docs})
                    report.setdefault('data_checks',[]).append(dict(path=str(path),documents=len(corpus.docs),windows=len(windows),
                        tokens=sum(d[1] for d in corpus.docs),bytes=sum(d[3] for d in corpus.docs)))
                finally: corpus.close()
        if len(docs)==2 and docs[0]&docs[1]: raise ValueError('Train/validation exact overlap in inspected slices')
    output=json.dumps(report,indent=2); print(output)
    if a.out: pathlib.Path(a.out).write_text(output,encoding='utf8')

if __name__=='__main__': main()
