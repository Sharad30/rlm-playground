# MILESTONES.md

A practical index of what each milestone **delivers** — the files, how to run/verify
it, and its status. For the *why* behind each (design decisions, divergences from the
reference repos, bugs found), see [`LEARNING_NOTES.md`](LEARNING_NOTES.md). For the
Milestone-0 study of the three reference repos, see [`REFERENCE_NOTES.md`](REFERENCE_NOTES.md).

All 7 milestones are complete: **105 tests pass** (nearly all zero-spend), ruff clean,
~$0.66 total live API spend across the smoke/compare/eval runs.

| # | Milestone | Status | Verify with |
|---|---|---|---|
| 0 | Reference study & reuse decisions | ✅ | read `docs/REFERENCE_NOTES.md` |
| 1 | Metering, pricing, budgets, `report` CLI | ✅ | `just test` · `rlm-lab report` |
| 2 | Subprocess sandbox | ✅ | `uv run pytest tests/test_sandbox.py` |
| 3 | Core loop vs mocked LM (zero spend) | ✅ | `uv run pytest tests/test_rlm.py` |
| 4 | Live smoke test | ✅ | `uv run python scripts/smoke_test.py` |
| 5 | Baselines + `compare` | ✅ | `rlm-lab compare --file … --query …` |
| 6 | Eval harness (LLM-as-judge) | ✅ | `rlm-lab eval --doc … --items …` |
| 7 | JSONL renders in rlm-official's visualizer | ✅ | see Milestone 7 below |

---

## Milestone 0 — Reference study & reuse decisions

**Does:** Clones the three reference repos into `references/` (gitignored) and produces a
faithful technical study, ending in a reuse-decisions table (port / ours / stub, per
component).

**Delivers:** `docs/REFERENCE_NOTES.md`.

**Key decision:** port the loop from rlm-minimal, but take the `answer`-dict FINAL
mechanism from rlm-official (not rlm-minimal's `FINAL()` regex); build metering ourselves;
emit trajectory JSONL compatible with rlm-official's visualizer; borrow sanjaya's Phase 2/3
ergonomics.

---

## Milestone 1 — Metering, pricing, budgets, trajectory logging, `report` CLI

**Does:** Meters every API call before any RLM logic exists. Prices calls from **all four**
Anthropic usage components (input / output / cache-read / cache-write), enforces hard
per-query budget caps, and logs trajectories in the visualizer-compatible schema.

**Delivers:**
- `src/rlm_lab/config.py` — single source of truth (models, budgets, truncation, sandbox, paths)
- `src/rlm_lab/pricing.py` + `pricing.toml` — `$/MTok` table + `Usage` + `cost_usd`
- `src/rlm_lab/meter.py` — `Meter` (one priced `CallRecord` per call, fans to sinks)
- `src/rlm_lab/ledger.py` — `QueryLedger` (root/sub split, counts, wall time) + budget guards
- `src/rlm_lab/trajectory.py` — `RunWriter`: `metadata`+`iteration` JSONL + `calls.jsonl`/`ledger.json` sidecars
- `src/rlm_lab/report.py` + `rlm-lab report` — per-run table, latency p50/p95, cumulative spend

**Run/verify:** `just test` (unit tests, zero spend) · `rlm-lab report` (reads `runs/`).

---

## Milestone 2 — Subprocess sandbox

**Does:** Runs REPL code in a **namespace-isolated subprocess** with a hard per-cell timeout
and restricted imports. Holds `ctx` and the `answer` dict; bridges `llm_query` back to the
parent (where the metered sub-LM lives) over a socket.

**Delivers:** `src/rlm_lab/sandbox/` — `base.py` (`Sandbox` protocol mirroring rlm-official's
`BaseEnv`; `ExecResult`), `protocol.py` (length-prefixed JSON framing), `_worker.py` (in-process
worker: SIGALRM timeout, import allowlist, `answer` sentinel), `subprocess_sandbox.py` (parent
side: spawn, service `llm_query`, teardown).

**Run/verify:** `uv run pytest tests/test_sandbox.py` (real subprocesses, zero spend — covers
timeout recovery, import blocking, `llm_query` bridge, `answer` FINAL, isolation).

---

## Milestone 3 — Core loop vs a mocked LM (zero spend)

**Does:** The RLM loop (`rlm_completion`) wired together: sandbox + Meter + ledger + trajectory,
driven by a **mocked LM** so the whole integration is tested without any API calls. Proves the
two core invariants — the root's message history can never contain the full `ctx`, and stdout is
truncated before re-entering history.

**Delivers:**
- `src/rlm_lab/rlm.py` — `rlm_completion(query, context, cfg, *, root_client, sub_client) -> RLMResult`
- `src/rlm_lab/context.py` — `ContextObject` protocol, `TextContext`, `ImageContext`/`VideoContext` stubs
- `src/rlm_lab/clients/` — `LMClient` protocol, `LMResponse`, `MockLM` (deterministic, zero spend)
- `src/rlm_lab/prompts.py` + `prompts/root_system.txt` — root system prompt + per-turn messages

**Run/verify:** `uv run pytest tests/test_rlm.py` — asserts FINAL protocol, delegation-is-metered,
budget/max-iter stops, no-code nudge, one-block-per-turn, and the **context-leak invariant**.

---

## Milestone 4 — Live smoke test (first real spend)

**Does:** First real API run. Generates a synthetic ~200KB document with a planted fact, prints a
**cost estimate**, and only runs live with `--go`. Confirms the RLM retrieves the fact under real
metering.

**Delivers:**
- `src/rlm_lab/clients/anthropic.py` — real client (prompt caching, all 4 usage fields)
- `src/rlm_lab/synthetic.py` — deterministic coherent doc + planted "magic number" facts
- `scripts/smoke_test.py` — estimate-first, spend-only-with-`--go`
- `rlm-lab ask --file … --query …` — live single-document query

**Run/verify:** `uv run python scripts/smoke_test.py` (estimate only, no spend) →
`uv run python scripts/smoke_test.py --go` (live, ~$0.02). Requires `ANTHROPIC_API_KEY` or an
`ant auth login` profile.

---

## Milestone 5 — Baselines + `compare`

**Does:** Adds the vanilla baseline (stuff the whole doc into one metered call, flag truncation)
and a `compare` command that runs RLM vs vanilla on the same document with a cost comparison.

**Delivers:**
- `src/rlm_lab/baselines.py` — `vanilla_completion(...)` (same Meter path, role `"vanilla"`, redacted log)
- vanilla prompt helpers in `src/rlm_lab/prompts.py`
- `rlm-lab compare --file … --query …`

**Run/verify:** `uv run pytest tests/test_baselines.py` (zero spend) ·
`rlm-lab compare --file doc.txt --query "…"` (live). Live result on the 200KB doc: RLM ~9×
cheaper than vanilla on a retrieval query, both correct.

---

## Milestone 6 — Eval harness (LLM-as-judge, cost-vs-quality)

**Does:** Runs a small `{query, gold}` set through RLM + vanilla, scores each answer with a
**metered LLM-as-judge**, and emits a per-method accuracy / cost / tokens / latency table.

**Delivers:**
- `src/rlm_lab/eval/` — `dataset.py` (JSONL items), `judge.py` (metered judge + `exact_match`),
  `harness.py` (`run_eval` + `render_eval`)
- `scripts/build_eval.py` — generate a doc + items + cost estimate
- `rlm-lab eval --doc … --items … [--methods rlm,vanilla]`

**Run/verify:** `uv run pytest tests/test_eval.py` (zero spend) → `uv run python
scripts/build_eval.py` → `rlm-lab eval --doc eval_data/doc.txt --items eval_data/items.jsonl`
(live). Live result: both methods 3/3 correct; RLM ~3× cheaper, vanilla ~3× faster.

---

## Milestone 7 — JSONL renders in rlm-official's visualizer

**Does:** Verifies (zero spend) that our trajectory JSONL renders in rlm-official's `visualizer/`
— closing the Milestone-0 decision to reuse their UI instead of building one.

**Delivers:** verified compatibility (no new `src` beyond a one-line prompt tweak so the visualizer
extracts our query via its `original query: "…"` heuristic).

**Run/verify:**
```sh
cd references/rlm-official/visualizer
npm install
npm run dev            # serves http://localhost:3000
# then drag a runs/<ts>/rlm_*.jsonl (or vanilla_*.jsonl) file into the upload box
```
Upload the **trajectory** file (`rlm_*.jsonl` / `vanilla_*.jsonl`), not the `calls.jsonl` /
`ledger.json` sidecars (those are our cost source-of-truth, a different schema).

---

## Not yet built (future work)

- **Commit history** — everything is currently uncommitted on `main`.
- **Synthesis-type eval queries** — all eval items so far are retrieval (RLM's best case);
  synthesis queries force many sub-LM passes and would map the rest of the cost/quality frontier.
- **Phase 2/3** — `ImageContext`/`VideoContext` are docstring stubs; the `@tool` decorator and
  depth>1 recursion (swap `llm_query` for a nested RLM) are designed-for but not implemented.
