"""Pure metadata/config helpers: no model allocation or training."""
import hashlib,json,pathlib
import yaml

def read_config(path):
    from check_config import audit_text
    text=pathlib.Path(path).read_text(encoding='utf-8-sig')
    rows=audit_text(text)
    missing=[r['setting']+': '+','.join(r['issues']) for r in rows if r['issues']]
    if missing:
        raise ValueError('Config is not runnable: '+ '; '.join(missing) + '. Use tiny_v0.yaml for the reference; production sizes await TSAI on 31 Oct.')
    c=yaml.safe_load(text);m=c['model'];t=c['training']
    for k in ('hidden_size','layers','heads','experts','intermediate_size','context_length','vocab_size','pos_dim'):
        if not isinstance(m[k],int) or m[k]<=0:raise ValueError(k+' must be positive integer')
    if m['hidden_size']%m['heads'] or (m['hidden_size']//m['heads'])%2:raise ValueError('RoPE head dimension must be even')
    if m['top_k']!=1:raise ValueError('Only top-1 routing implemented')
    if m['embedding']!='kronecker':raise ValueError('Kronecker input embedding is mandatory')
    if m['vocab_size']!=131072 or m['pos_dim']!=32:raise ValueError('This contract pins Brahmic 131K and 32 byte positions')
    for k in ('global_batch','micro_batch','steps','eval_every','eval_windows','flush_every'):
        if not isinstance(t[k],int) or t[k]<=0:raise ValueError(k+' must be positive integer')
    for key in ('learning_rate','beta1','beta2','eps','weight_decay','gradient_clip','router_aux_coefficient'):
        if not isinstance(t[key],(int,float)) or isinstance(t[key],bool):
            raise ValueError('training.'+key+' must be a numeric YAML scalar (write exponents as 1.0e-8)')
    if t['learning_rate']<=0 or t['eps']<=0:raise ValueError('Optimizer rates/epsilon must be positive')
    return c

def parameter_estimate(c):
    m=c['model'];d=m['hidden_size'];e=m['experts'];f=m['intermediate_size'];L=m['layers']
    parts=dict(kronecker=256*m['pos_dim']*d,output_head=m['vocab_size']*d,
        attention=L*4*d*d,experts=L*e*3*d*f,routers=L*d*e,norms=(2*L+1)*d)
    return dict(parts,total=sum(parts.values()))

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def exact_byte_buffers(path,pos_dim=32):
    """Invert ByteLevel alphabet; never decode partial UTF-8 through replacement text."""
    artifact=json.loads(pathlib.Path(path).read_text(encoding='utf-8-sig'))
    if artifact['decoder']['type']!='ByteLevel':raise ValueError('Expected pinned ByteLevel tokenizer')
    vocab=artifact['model']['vocab'];size=max(vocab.values())+1
    if size!=131072:raise ValueError('Unexpected vocabulary size')
    bs=list(range(33,127))+list(range(161,173))+list(range(174,256));cs=bs[:];n=0
    for b in range(256):
        if b not in bs:bs.append(b);cs.append(256+n);n+=1
    inverse={chr(c):b for b,c in zip(bs,cs)}
    specials={x['id']:x['content'] for x in artifact['added_tokens'] if x['special']}
    byte_buffer=bytearray(size*pos_dim);lengths=[]
    by_id={i:piece for piece,i in vocab.items()}
    if set(by_id)!=set(range(size)):raise ValueError('Noncontiguous token IDs')
    for i in range(size):
        raw=specials[i].encode('utf-8') if i in specials else bytes(inverse[ch] for ch in by_id[i])
        if not 0<len(raw)<=pos_dim:raise ValueError(f'Token {i} has invalid byte length: {len(raw)}')
        lengths.append(len(raw));byte_buffer[i*pos_dim:i*pos_dim+len(raw)]=raw
    return byte_buffer,lengths


# Original dataset gzip hashes mapped to independently computed plaintext hashes.
# This preserves verification when Kaggle decompresses files during upload.
KNOWN_DECOMPRESSED_SHA256 = {
    '10f1d0d10888d05a0f52829deaa6a06412dedbf70448caed47e0a0d2708471c0': '72129fad3414f99bc6d34e0c8e0a981ad3d9070417dd23c1a2570021ebddbfac',
    '8a76b0907353550020dac7659d55cf5178aff8d40ef402289e6ee899f8ddf0aa': '61ee30c2d795d28fb0a6c45f92939dbf3324c1c58a9d235e0727e2ef7214f31c',
}

def open_jsonl(path):
    import gzip
    path = pathlib.Path(path)
    if path.exists():
        return gzip.open(path, 'rt', encoding='utf-8')
    plain = path.with_suffix('')
    if path.name.endswith('.jsonl.gz') and plain.is_file():
        return plain.open('rt', encoding='utf-8')
    raise FileNotFoundError(f'Neither {path} nor {plain} exists')

def verify_dataset_file(root, name, info):
    path = pathlib.Path(root) / name
    if path.is_file():
        expected = info['sha256']
    elif name.endswith('.jsonl.gz') and path.with_suffix('').is_file():
        path = path.with_suffix('')
        expected = info.get('uncompressed_sha256') or KNOWN_DECOMPRESSED_SHA256.get(info['sha256'])
        if not expected:
            raise ValueError('No independently recorded plaintext hash for ' + name)
    else:
        raise FileNotFoundError('Missing dataset file: ' + str(path))
    if sha256(path) != expected:
        raise ValueError('Dataset hash mismatch: ' + name)
