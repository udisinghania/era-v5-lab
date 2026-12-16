
import importlib.util, json, struct, sys
s = importlib.util.spec_from_file_location("dc", 'D:\\github_repos\\era-v5-lab\\teams\\03-tokenizer\\encoder_checks\\dict_checks.py'); dc = importlib.util.module_from_spec(s); sys.modules["dc"] = dc
s.loader.exec_module(dc)
base = dc.ec.Encoder(dc.ec.RELEASE / "tokenizer.json"); rows = dc.load_package('C:\\Users\\udisi\\Documents\\Codex\\2026-11-28\\g5-final-week-briefing\\tmp\\audit-g3-dictionary\\test_encoder_v2_seam_speaks_th0\\p')[2]
enc = dc.ReferenceEncoder(base, rows, dc.Layout(60, {'Devanagari': 3, 'Tamil': 2}))
assert sys.argv[1:3] == ["serve", "unit"], sys.argv                              # the command is a real serve command
eos, field, check, batch = int(sys.argv[6]), sys.argv[7], sys.argv[8:] == ["check"], []
for line in sys.stdin.buffer:
    if line.strip():
        batch.append(json.loads(line)[field])
        continue
    out = [ids + ([eos] if eos >= 0 else []) for ids in enc.encode_batch(batch)]
    w = sys.stdout.buffer
    w.write(struct.pack("<II", 0x53544B32 if check else 0x53544B31, len(out)))
    for t, ids in zip(batch, out):
        w.write(struct.pack("<IQQ", len(ids), len(base.normalize(t).encode()), len(t.encode())))
        if check:
            w.write(struct.pack("<I", 1))
    for ids in out:
        w.write(struct.pack(f"<{len(ids)}I", *ids))
    w.flush()
    batch = []
