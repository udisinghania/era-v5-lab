from pathlib import Path
import ast

root = Path('/kaggle/working/team5_bundle/harness')
p = root/'model.py'
text = p.read_text(encoding='utf-8-sig')
old = '            if indices.numel():\n                out[indices]=expert(flat[indices])*probs[indices,i,None].to(flat.dtype)\n            # Keep every expert attached to the graph on every rank, even if unused.\n            out=out+sum(p.sum()*0.0 for p in expert.parameters())'
new = "            # Call every module, including empty-token batches. Never read an\n            # expert's partitioned weights directly outside its forward method.\n            expert_output=expert(flat.index_select(0,indices))\n            weighted=expert_output*probs[indices,i,None].to(flat.dtype)\n            out=out.index_copy(0,indices,weighted)"
if old in text:
    text = text.replace(old, new)
elif new not in text:
    raise RuntimeError('Unexpected model.py version; stop and share the file.')
ast.parse(text)
p.write_text(text, encoding='utf-8')

p = root/'run.py'
text = p.read_text(encoding='utf-8-sig')
anchor = "    if args.backend=='deepspeed':\n        import deepspeed\n"
replacement = anchor + "        from deepspeed.utils import set_z3_leaf_modules\n        from model import Top1MoE\n        set_z3_leaf_modules(base,[Top1MoE])\n"
if 'set_z3_leaf_modules(base,[Top1MoE])' not in text:
    if anchor not in text:
        raise RuntimeError('Unexpected run.py version; stop and share the file.')
    text = text.replace(anchor, replacement)
ast.parse(text)
p.write_text(text, encoding='utf-8')
print('Patched expert lifecycle and ZeRO-3 leaf registration. No training started.')
