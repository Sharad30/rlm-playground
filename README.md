# rlm-lab

A from-scratch implementation of the **Recursive Language Model (RLM)** paradigm
(Zhang, Kraska, Khattab — arXiv:2512.24601), built for learning and practical use,
with **cost and token metering as a first-class, day-one concern**.

The full input lives as a variable (`ctx`) inside a persistent Python REPL. The
root LM never sees the raw text — only its metadata and the query — and iteratively
writes Python we execute. Inside the REPL it can call `llm_query(prompt) -> str`
(a sub-LM) over slices of the data, then submit its answer via an `answer` dict.

Phase 1 targets documents/text; the architecture anticipates Phase 2 (images/VLM)
and Phase 3 (video).

## Status

**All 7 milestones complete.** 105 tests pass (nearly all zero-spend), ruff clean.
See [`docs/MILESTONES.md`](docs/MILESTONES.md) for what each milestone delivers and how to
verify it, [`docs/LEARNING_NOTES.md`](docs/LEARNING_NOTES.md) for the design rationale and
bugs found, and [`docs/REFERENCE_NOTES.md`](docs/REFERENCE_NOTES.md) for the reference study.

| # | Milestone | # | Milestone |
|---|---|---|---|
| 0 | Reference study & reuse decisions ✅ | 4 | Live smoke test ✅ |
| 1 | Metering, pricing, budgets, `report` ✅ | 5 | Baselines + `compare` ✅ |
| 2 | Subprocess sandbox ✅ | 6 | Eval harness (LLM-as-judge) ✅ |
| 3 | Core loop vs mocked LM (zero spend) ✅ | 7 | JSONL renders in rlm-official's visualizer ✅ |

## Quickstart

```sh
just setup           # uv venv + editable install + dev deps
just test            # run the test suite
just report          # cost/spend report across runs/  (empty until you run queries)
cp .env-example .env # add your ANTHROPIC_API_KEY
```

## Layout

```
src/rlm_lab/
  config.py       # single source of truth: models, budgets, truncation, paths
  pricing.py      # $/MTok table + cost from all 4 usage components
  meter.py        # Meter: one priced CallRecord per API call
  ledger.py       # QueryLedger: per-query accounting + hard budget guards
  trajectory.py   # visualizer-compatible JSONL writer + cost sidecars
  report.py       # aggregate cost/latency across runs/
  rlm.py          # the RLM loop: rlm_completion(query, context, cfg) -> RLMResult
  context.py      # ContextObject protocol + TextContext (+ Image/Video stubs)
  sandbox/        # namespace-isolated subprocess REPL (SIGALRM timeout, llm_query bridge)
  clients/        # LMClient protocol; AnthropicClient (live) + MockLM (tests)
  baselines.py    # vanilla_completion (single stuffed call, for compare)
  eval/           # dataset + metered LLM-as-judge + cost-vs-quality harness
  synthetic.py    # deterministic long-context docs with planted facts
  cli.py          # rlm-lab {report, ask, compare, eval}
pricing.toml      # per-model prices — VERIFY before trusting cost numbers
prompts/          # root system prompt (plain text)
scripts/          # smoke_test.py, build_eval.py
```

Cost fields ride along as extra keys in the trajectory JSONL, which rlm-official's
`visualizer/` tolerates — so you can run their UI against this repo's `runs/`.
