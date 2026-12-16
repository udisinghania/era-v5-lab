from pathlib import Path

source = Path(r'D:\github_repos\era-v5-lab\teams\05-architecture\harness\train_week2.py')
text = source.read_text(encoding='utf-8')

def replace(old, new):
    global text
    if text.count(old) != 1:
        raise RuntimeError('Unexpected native trainer context: ' + old[:100])
    text = text.replace(old, new)

replace('    p.add_argument("--seed", type=int)\n', '''    p.add_argument("--growth-stage", type=Path, help="Frozen growth stage declaration; engineering smoke integration")
    p.add_argument("--prepare-only", action="store_true", help="Publish an untrained native step-zero template; no evaluation or updates")
    p.add_argument("--seed", type=int)
''')
replace('    if args.smoke_steps <= 0 or (args.stop_after is not None and args.stop_after <= 0):\n', '''    growth_stage = None
    if args.growth_stage:
        from week2.growth_native import read_stage
        growth_stage = read_stage(args.growth_stage)
        if not args.smoke:
            p.error("Growth integration is engineering-only until protocol/data quality inputs are frozen")
        if args.checkpoint_store or args.resume_committed or args.no_checkpoint:
            p.error("Growth integration currently requires the native file checkpoint path")
        if growth_stage["kind"] != "dense" and not args.prepare_only and not args.resume:
            p.error("Non-dense growth must resume a converted native stage-zero checkpoint")
    if args.prepare_only and (growth_stage is None or args.resume):
        p.error("--prepare-only requires --growth-stage and cannot be combined with resume")
    if args.smoke_steps <= 0 or (args.stop_after is not None and args.stop_after <= 0):
''')
replace('    optimizer = build_optimizer(model, cfg["optim"])\n', '''    optimizer = build_optimizer(model, cfg["optim"])
    growth_optimizer_layout = None
    if growth_stage is not None:
        from week2.growth_optimizer import audit_optimizer
        growth_optimizer_layout = audit_optimizer(model, optimizer)["layout"]
        if growth_stage["kind"] == "dense" and (
            cfg["model"]["moe"]["num_experts"], cfg["model"]["moe"]["top_k"],
            cfg["model"]["moe"]["num_shared"]
        ) != (1, 1, 0):
            p.error("Fresh dense growth source requires one expert, top-1 and no shared experts")
''')
replace('    # Resume checks bind the checkpoint to the resolved inputs and source hashes.\n', '''    if growth_stage is not None:
        identity["growth_stage"] = growth_stage
    # Resume checks bind the checkpoint to the resolved inputs and source hashes.
''')
replace('    args.out.mkdir(parents=True, exist_ok=True)\n    manifest = {\n', '''    growth_lineage = {}
    if growth_stage is not None and checkpoint is not None:
        native = checkpoint.get("growth_native", {})
        if native.get("identity") != identity or native.get("optimizer_layout") != growth_optimizer_layout:
            p.error("Growth checkpoint metadata/optimizer layout differs")
        growth_lineage = native.get("lineage", {})
        if growth_stage["kind"] != "dense" and not growth_lineage.get("conversion_sha256"):
            p.error("Non-dense growth checkpoint lacks its conversion lineage")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {
''')
replace('    if data_load_started is not None:\n        manifest["data_load_seconds"] = data_load_seconds\n', '''    if growth_stage is not None:
        manifest["growth_lineage"] = growth_lineage
        manifest["prepare_only"] = args.prepare_only
    if data_load_started is not None:
        manifest["data_load_seconds"] = data_load_seconds
''')
replace('        if not rows:\n            row = dict(\n', '        if not rows and not args.prepare_only:\n            row = dict(\n')
replace('        steps = cfg["run"]["steps"]\n', '        steps = completed if args.prepare_only else cfg["run"]["steps"]\n')
replace('            x, y, lengths = stream.next(device)\n', '''            batch_tick = time.perf_counter()
            x, y, lengths = stream.next(device)
            batch_fetch_ms = (time.perf_counter() - batch_tick) * 1000
''')
replace('            optimizer.step()\n', '''            if growth_stage is not None and device.type == "cuda":
                torch.cuda.synchronize()
            optimizer_tick = time.perf_counter()
            optimizer.step()
            if growth_stage is not None and device.type == "cuda":
                torch.cuda.synchronize()
            optimizer_ms = (time.perf_counter() - optimizer_tick) * 1000
''')
replace('            if sample_expert_load:\n                row["expert_load"] = model.finish_expert_load()\n', '''            if growth_stage is not None:
                row.update({
                    "perf/optimizer_ms": optimizer_ms,
                    "perf/optimizer_fraction": optimizer_ms / ms if ms else 0.0,
                    "perf/batch_fetch_ms": batch_fetch_ms,
                    "perf/useful_tokens_per_second": count / (ms / 1000),
                    "train/stage_scored_tokens": tokens,
                    "train/cumulative_scored_tokens": growth_lineage.get("source_cumulative_tokens", 0) + tokens,
                    "perf/peak_gpu_alloc_gb": torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else 0.0,
                })
            if sample_expert_load:
                row["expert_load"] = model.finish_expert_load()
''')
replace('                    "wall_seconds": wall,\n                },\n                args.out / "checkpoint.pt",', '''                    "wall_seconds": wall,
                    **({"growth_native": {
                        "schema_version": 1, "identity": identity,
                        "optimizer_layout": growth_optimizer_layout, "lineage": growth_lineage,
                    }} if growth_stage is not None else {}),
                },
                args.out / "checkpoint.pt",''')
destination = Path(__file__).resolve().parent / 'growth-build/train_week2.py'
destination.write_text(text, encoding='utf-8')
print('Prepared native trainer growth extension:', destination)
