"""Copy the pinned harness locally; add only per-step CUDA peak instrumentation."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for source in args.source.rglob("*.py"):
        relative = source.relative_to(args.source)
        destination = args.destination / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())
        hashes[str(relative)] = hashlib.sha256(source.read_bytes()).hexdigest()
    trainer = args.destination / "train_week2.py"
    text = trainer.read_text(encoding="utf8")
    needle = "            tick = time.perf_counter()"
    assert text.count(needle) == 1
    text = text.replace(needle, '            if device.type == "cuda":\n                torch.cuda.reset_peak_memory_stats(device)\n' + needle)
    needle = '                "perf/step_ms": ms,'
    assert text.count(needle) == 1
    text = text.replace(needle, needle + '\n                "perf/peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0,')
    trainer.write_text(text, encoding="utf8")
    (args.destination.parent / "reference_source_hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf8")
    print("Copied reference; only train_week2.py has peak-memory instrumentation", flush=True)


if __name__ == "__main__":
    main()
