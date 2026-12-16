from pathlib import Path
p=Path('outputs/g5-week2-harness-on-lead/teams/05-architecture/harness/week2/config.py')
old=p.read_text();validation=old[old.index('def validate(c):'):]
prefix='''"""Adapt lead-owned G5 arm files; do not load mutable G6 defaults."""
from pathlib import Path
import copy
import hashlib
import math
import yaml

TEAM = Path(__file__).resolve().parents[2]

class UniqueLoader(yaml.SafeLoader):
    pass

def _mapping(loader, node, deep=False):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in result:
            raise ValueError("Duplicate YAML key: " + str(key))
        result[key] = loader.construct_object(value_node, deep=deep)
    return result

UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)

def merge(base, override):
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result

def read_yaml(path):
    value = yaml.load(Path(path).read_text(encoding="utf8"), Loader=UniqueLoader)
    if not isinstance(value, dict):
        raise ValueError("Config must be a mapping: " + str(path))
    return value

def load(path, seen=None):
    """Load small harness resolution files, not the G6-inheriting arm tree."""
    path = Path(path).resolve()
    seen = set() if seen is None else set(seen)
    if path in seen:
        raise ValueError("Config inheritance cycle")
    seen.add(path)
    obj = read_yaml(path)
    parent = obj.pop("inherit", None)
    return merge(load(path.parent / parent, seen), obj) if parent else obj

def _unknown(obj, allowed, context):
    extra = set(obj) - set(allowed)
    if extra:
        raise ValueError(context + ": unsupported fields " + str(sorted(extra)))

def load_runtime(arm_path, runtime_path=None):
    """Resolve G5 declarations to a native runtime config with recorded provenance.

    Only the lead's G5 chain is merged. Stop at t1/t2/t3 BEFORE its G6 inherit.
    Missing dimensions fail; no copied profile constants or default ratio fallback.
    """
    runtime_path = Path(runtime_path or TEAM / "configs/week2/runtime.yaml").resolve()
    team = runtime_path.parents[2]
    arms_root = (team / "configs/arms").resolve()
    runtime = read_yaml(runtime_path)
    _unknown(runtime, ["contract", "model", "optim", "run", "approval", "evaluation", "budgets"], "runtime")
    _unknown(runtime["model"], ["embedding", "activation", "position", "rope_theta", "rotary_fraction", "norm_eps", "head_mode", "tie_embeddings", "head_weight_chunk_size", "reversible", "mtp", "mtp_weight", "attn_impl", "ce_impl", "moe"], "runtime.model")
    _unknown(runtime["model"]["moe"], ["bias", "dispatch", "bias_gamma"], "runtime.model.moe")
    _unknown(runtime["optim"], ["betas", "eps", "schedule"], "runtime.optim")
    _unknown(runtime["run"], ["micro_batch_size", "eval_every_steps", "compile", "flush_every_steps"], "runtime.run")
    plan = team / "experiments/plan_v1.md"
    plan_hash = hashlib.sha256(plan.read_bytes()).hexdigest()
    if plan_hash != runtime["contract"]["plan_sha256"]:
        raise ValueError("Lead plan changed: review budgets and refresh the runtime contract after merge")
    path = Path(arm_path).resolve()
    seen, nodes, sources = set(), [], []
    while True:
        if not path.is_relative_to(arms_root):
            raise ValueError("Arm inheritance must stay inside the lead G5 configs/arms tree")
        if path in seen:
            raise ValueError("Arm inheritance cycle")
        seen.add(path)
        obj = read_yaml(path)
        _unknown(obj, ["inherit", "intended", "model", "optim", "run"], "lead arm")
        sources.append({"path": path.relative_to(team).as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        parent = obj.pop("inherit", None)
        nodes.append(obj)
        if path.parent == arms_root and path.stem in ["t1", "t2", "t3"]:
            profile = path.stem.upper()
            if obj.get("intended", {}).get("arm") != profile:
                raise ValueError("Lead profile identity does not match filename")
            break
        if not parent:
            raise ValueError("Arm does not reach a lead t1/t2/t3 profile")
        path = (path.parent / parent).resolve()
    declared = {}
    for obj in reversed(nodes):
        declared = merge(declared, obj)
    src = declared["model"]
    _unknown(src, ["vocab_size", "block_size", "n_layer", "n_head", "n_kv_head", "n_embd", "mlp_ratio", "embedding", "ke_max_pos", "ke_mode", "ffn", "moe", "activation", "position", "rope_theta", "tie_embeddings", "reversible", "mtp", "mtp_weight", "attn_impl", "ce_impl", "norm_eps", "rotary_fraction", "head_mode"], "lead model")
    _unknown(src["moe"], ["num_experts", "num_shared", "top_k", "ffn_hidden", "bias", "dispatch", "bias_gamma"], "lead model.moe")
    _unknown(declared["optim"], ["name", "lr", "weight_decay", "muon_lr", "schedule", "warmup_steps", "betas", "eps"], "lead optim")
    _unknown(declared["run"], ["seed", "batch_size", "grad_clip", "dtype", "compile", "steps", "max_time_min"], "lead run")
    if src.get("embedding") not in ["ke1", "g4_raw_ke"] or src.get("ffn") != "moe":
        raise ValueError("Native harness requires the declared Kronecker/MoE path")
    model = copy.deepcopy(runtime["model"])
    for key in ["vocab_size", "block_size", "n_layer", "n_head", "n_kv_head", "n_embd", "ke_max_pos"]:
        if key not in src:
            raise ValueError("Missing explicit lead dimension: model." + key)
        model[key] = src[key]
    for key in ["activation", "position", "rope_theta", "tie_embeddings", "reversible", "mtp", "mtp_weight", "attn_impl", "ce_impl", "norm_eps", "rotary_fraction", "head_mode"]:
        if key in src:
            model[key] = src[key].lower() if key in ["activation", "position"] and isinstance(src[key], str) else src[key]
    model["moe"] = merge(model["moe"], src["moe"])
    explicit_width = src["moe"].get("ffn_hidden")
    intended_width = declared.get("intended", {}).get("instructor_expert_ffn")
    if explicit_width is not None and intended_width is not None and explicit_width != intended_width:
        raise ValueError("Explicit expert width disagrees with lead intended width")
    width = explicit_width if explicit_width is not None else intended_width
    if type(width) is not int or width <= 0:
        raise ValueError("Missing absolute expert width; refuse mlp_ratio fallback")
    ratio = src.get("mlp_ratio")
    if ratio is not None and (type(ratio) not in [float, int] or ratio * model["n_embd"] != width):
        raise ValueError("Lead ratio and absolute expert width conflict")
    model["moe"]["ffn_hidden"] = width
    optim = merge(runtime["optim"], declared["optim"])
    if optim.get("warmup_steps", 0) != 0:
        raise ValueError("Warmup schedule not implemented; do not ignore it")
    optim.pop("warmup_steps", None)
    run = merge(runtime["run"], runtime["budgets"][profile])
    run = merge(run, declared["run"])
    return {"intended": {"profile": profile, "arm": declared["intended"]["arm"], "lead_intent": declared["intended"]},
            "model": model, "optim": optim, "run": run,
            "approval": copy.deepcopy(runtime["approval"]), "evaluation": copy.deepcopy(runtime["evaluation"]),
            "provenance": {"arm_sources": sources, "runtime_sha256": hashlib.sha256(runtime_path.read_bytes()).hexdigest(),
                           "plan_sha256": plan_hash, "lead_snapshot": runtime["contract"]["lead_snapshot"],
                           "expert_width_source": "model.moe.ffn_hidden" if explicit_width is not None else "intended.instructor_expert_ffn",
                           "g6_inheritance": "not loaded; explicit G5 declarations only"}}

'''
p.write_text(prefix+validation,encoding='utf8')
# Only the canonical arm config is selected on the command line.
team=p.parents[2]
q=team/'harness/train_week2.py';s=q.read_text().replace('load, merge, validate, apply_arm','load, load_runtime, merge, validate')
s=s.replace('    p.add_argument("--arm",type=Path,help="Lead\'s configs/arms file; translates only its explicit experiment changes")','    p.add_argument("--runtime",type=Path,help="Harness-only runtime contract; dimensions remain lead-owned")')
s=s.replace('    cfg=load(args.config)\n    if args.arm:cfg=apply_arm(cfg,args.arm)','    cfg=load_runtime(args.config,args.runtime)')
q.write_text(s,encoding='utf8')
q=team/'harness/check_week2.py';s=q.read_text().replace('load,apply_arm,validate','load,load_runtime,validate').replace('p.add_argument("--arm",type=Path)','p.add_argument("--runtime",type=Path)')
s=s.replace('        cfg=load(a.config)\n        if a.arm:cfg=apply_arm(cfg,a.arm)','        cfg=load_runtime(a.config,a.runtime)')
q.write_text(s,encoding='utf8')
print('Native harness now resolves canonical lead arm files directly')
