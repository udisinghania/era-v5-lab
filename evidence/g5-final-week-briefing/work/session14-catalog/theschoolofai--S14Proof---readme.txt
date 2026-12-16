# S14Proof

`S14Proof` is the verification harness for Session 14's `S14Code` runtime. It
holds no copy of the runtime. It reaches into the sibling `../S14Code` checkout
for the pure builders and validators, and talks to the running service over
HTTP. Keep the three directories side-by-side:

```
workshop/
├── glc_v3/      # the LLM gateway, on port 8111 (Gemini)
├── S14Code/     # the folded Session 14 runtime + generative-UI, on port 8113
└── S14Proof/    # this harness — deliberately depends on ../S14Code
```

`S14Code` is one FastAPI service that serves both the agent API and the UI:
`/v1/agent/runs`, `/v1/catalog`, `/v1/runs/{id}/surface`, `/v1/runs/{id}/events`,
`/v1/runs/{id}/snapshot`, `/v1/harness/surface`, `/v1/validate`, `/v1/action`,
`/s/{id}`. `S14Proof` imports its pure modules (`s13code.ui.validator`,
`s13code.ui.surface`, `s13code.ui.hitl`, `s13code.ui.agui`, `s13code.ui.fixtures`)
from `../S14Code` and otherwise exercises the live endpoints. It does **not**
install `S14Code` as a package — it puts the sibling directory on `sys.path`, so
the harness proves the exact code that ships rather than a re-implementation.

## Prerequisites

- **`glc_v3` gateway** running on port `8111` with a Gemini key (needed only for
  the optional live agent run).
- **`S14Code` runtime** running on port `8113` (serves the agent API and the UI).
- **Ollama** for embeddings (needed only for the optional live agent run).

The hermetic tests and every benchmark check except the live agent run need
only `S14Code`'s source on disk and, for the HTTP checks, the service listening
on 8113. The gateway and Ollama are optional: without them the live run is
recorded as `SKIP`, not a failure.

## Install and run the hermetic proofs

```bash
uv sync
uv run pytest -q
```

These import the pure builders and validators from `../S14Code` and assert the
core invariants with no running service: the 23-type catalog (15 A2UI-basic + 8
custom), the injection wall rejecting each hostile surface on the correct
invariant, HITL approval bound to the parked parameters, and one AG-UI
`STATE_SNAPSHOT` rebuilding the same state a full delta replay produces.

## Run the end-to-end benchmark

Start `S14Code` on port `8113` (and, for the live run, `glc_v3` on 8111 and
Ollama). Then:

```bash
uv run python run_benchmark.py                 # against http://127.0.0.1:8113
S14_BASE_URL=http://host:8113 uv run python run_benchmark.py
uv run python run_benchmark.py --no-live       # skip the live agent run
```

The benchmark records PASS / FAIL / SKIP for each check and writes a summary
table to `benchmark.md`:

1. `catalog` — `GET /v1/catalog` is the 23-type manifest (15 a2ui-basic + 8
   custom, told apart by each component's `source` field).
2. `harness_surface` — `GET /v1/harness/surface` is a clean in-catalog interface
   (0 rejected).
3. `injection_wall` — `POST /v1/validate` with each of the four hostile surfaces
   is rejected on the correct invariant (catalog / data-not-code / data-not-code
   / event).
4. `hitl_binding` — `/v1/action` allows a matching approve and refuses a widened
   one (409).
5. `reconnect_snapshot` — one AG-UI `STATE_SNAPSHOT` rebuilds the same state as a
   full replay, with no duplicated patches.
6. `live_run` — if a gateway (8111) and Ollama are up, drive one real agent run
   via `POST /v1/agent/runs` and confirm its composed surface validates
   in-catalog. Absent services → `SKIP`.

`run_benchmark.py` exits non-zero if any non-skipped check fails. `benchmark.md`
and `benchmark.json` are generated artifacts and are git-ignored; inspect them
locally before sharing.

## Relationship to student work

Students change `S14Code` and prove the change with this harness beside the
checkout. `S14Proof` and `glc_v3` change only when the assignment explicitly
requires a new proof case or gateway capability.
