# LEARNING_NOTES.md

Running log connecting what we build to the RLM paper (Zhang, Kraska, Khattab —
arXiv:2512.24601) and noting where rlm-lab diverges from the reference repos and why.

## Milestone 0 — reference study & reuse decisions

- **Symbolic handle, concretely.** In all three repos the paper's "the context is a variable, not
  a prompt" shows up as a REPL-resident `context`/`ctx` object the root only touches through code.
  rlm-minimal proves the core invariant we'll test: the root's message history contains executed
  *code + truncated stdout*, never the raw context. That invariant is the whole point — it's what
  makes an unbounded input fit a bounded root context window.

- **Environment-resident state cuts both ways (input *and* output).** The paper's REPL holds the
  input, but rlm-official's post-v0.1.2 change makes the *answer* environment-resident too: the
  model writes `answer["content"]=...; answer["ready"]=True` inside the REPL instead of emitting a
  `FINAL(...)` string. We adopt this over rlm-minimal's regex `FINAL()` — it's more faithful to the
  paradigm (state lives in the environment) and avoids rlm-minimal's bug where `FINAL(...)` fires
  even inside a code block.

- **Model-decided recursion is a swap, not a new code path.** rlm-minimal injects `llm_query` as a
  closure over a sub-LM object placed in REPL globals; deeper recursion is literally "replace the
  `Sub_LM` object with a nested `RLM_REPL`" (author's own note). rlm-official generalizes this to
  `(model, depth)` routing. Our takeaway: build the injected `llm_query` as a depth-parameterized
  factory now, run depth-1 in Phase 1, and get depth-N later with no loop changes.

- **Metering is genuinely ours because the references can't do it for Claude.** rlm-minimal stripped
  cost tracking entirely; rlm-official reads only `input_tokens`/`output_tokens` (dropping
  `cache_read`/`cache_creation`) and only its OpenAI client fills USD cost, so its `max_budget` cap
  is a *no-op with Anthropic*; sanjaya's own `test_token_cost_accounting.py` asserts its batched
  accounting under-reports 30-40%. Owning the `Meter` (4 usage fields + prompt caching + USD from a
  verified price table) is not gold-plating — it's the only way to get correct numbers here.

- **We can borrow a whole UI for free.** rlm-official's `visualizer/` parser tolerates extra JSON
  fields and treats any non-`metadata` line as an iteration. So if we emit its exact
  `metadata`+`iteration` JSONL schema and hang our cost fields off as extra keys, we get their
  `npm run dev` visualizer against our `runs/` without building a frontend — divergence cost: zero.

**Divergences banked so far:** (1) FINAL = `answer` dict, not `FINAL()` regex; (2) history stdout
truncation at 2 000 chars (ours), vs rlm-minimal's 100k; (3) sandbox = subprocess + `SIGALRM`
timeout, a simpler stand-in for rlm-official's jupyter-kernel isolation with the same guarantees;
(4) client adds prompt caching + full cache-token accounting the references lack.

## Milestone 1 — metering, pricing, budgets, trajectory logging, `report` CLI

- **Cost is a four-term sum, not two.** The paper's whole premise is trading a giant context for many
  small sub-LM calls plus a cached root prompt — which only pays off if you *measure* it. Anthropic's
  `usage.input_tokens` is the uncached remainder; cache read (~0.1×) and 5-min cache write (~1.25×) are
  billed separately. Our `cost_usd` counts all four (`input + output + cache_read + cache_write`), the
  exact accounting rlm-official's Anthropic client drops. This is why "metering is ours" was the right call.

- **The Meter is a choke point, not a decorator.** Every API call goes through `Meter.record(role,
  model, usage, latency)`, which prices it and fans the immutable `CallRecord` out to registered sinks
  (the `QueryLedger` and the `RunWriter`). A call physically cannot be un-metered, un-ledgered, or
  un-persisted — which is what "meter before any real workload" has to mean in practice.

- **Budget guards make model-decided recursion safe.** The paper lets the model choose its own chunking
  and recursion depth; unbounded, that's a runaway-cost risk. `QueryLedger.check_budget()` enforces hard
  caps (iters 15, sub-calls 30, cost $0.50, tokens) and returns a termination reason, so the loop (M3)
  can stop gracefully with `budget_exceeded=True` instead of silently burning spend.

- **Visualizer compatibility came for free by matching field names.** We emit rlm-official's exact
  `metadata` + `iteration` JSONL (down to `rlm_calls`, not `llm_calls`); our cost fields ride as extra
  keys their `parse-logs.ts` ignores, with raw records + summary in `calls.jsonl` / `ledger.json`
  sidecars. Verified end-to-end with a zero-spend synthetic run: `[$0.0976 | 87,300 tok | 2 iters |
  2 sub-calls | term=final]`, and `rlm-lab report` reads it back with latency p50/p95 and cumulative spend.

- **Divergence from references:** neither RLM repo produces correct Claude USD cost (rlm-official's
  `max_budget` is a no-op for Anthropic; sanjaya's own test proves its batched accounting under-reports).
  Our `Meter`/`QueryLedger`/`pricing.toml` are built from scratch and unit-tested (37 tests, zero spend).

## Milestone 2 — subprocess sandbox

- **The sub-LM lives in the parent; the sandbox only borrows it.** The paper's `llm_query` is a REPL
  function, but the model (Anthropic client + Meter + budget) must stay on the parent side. So the
  worker's `llm_query` is a *bridge*: it RPCs the prompt back over a socket, the parent runs the injected
  callback (metered), and the string returns into the REPL. This keeps the "symbolic handle" property —
  the sandbox holds `ctx`; the parent holds the intelligence and the accounting — and makes depth>1 a
  callback swap, not a new code path.

- **Environment-resident state, verified.** `ctx` and the `answer` dict truly live in an isolated process
  (a `print(cfg)` for a parent-side var raises `NameError` inside the sandbox). The `answer["ready"]=True`
  FINAL mechanism is read straight off the worker's namespace after each cell — genuine env-resident
  output state, exactly the rlm-official design we adopted over rlm-minimal's regex.

- **Timeout is a pause-able wall clock, not a kill.** SIGALRM enforces a hard per-cell budget and
  interrupts even `while True: pass` (Python checks signals between bytecodes), and the worker *survives*
  to run the next cell — namespace intact. Crucially, `llm_query` pauses the timer during the parent
  round-trip, so sub-LM latency doesn't eat the cell budget and the socket can't desync mid-call. This is
  our simpler stand-in for rlm-official's jupyter-kernel interrupt, with the same "isolate + hard-timeout
  + persist" guarantees.

- **Restricted imports as a guardrail, honestly labeled.** An allowlist (`re`/`json`/`math`/… pre-imported
  so user imports hit cache) + stripped builtins (`eval`/`exec`/`open`/`__import__` guarded). Like both
  reference REPLs, this is a guardrail, not a security boundary — documented as such; a blocked `import os`
  is reported into stderr and the sandbox keeps running.

- **Swappability preserved.** `Sandbox` is a `runtime_checkable` Protocol matching rlm-official's `BaseEnv`
  (`setup`/`load_context`/`execute_code`/`cleanup`), so their Docker/IPython env could drop in later with
  no loop change. 18 sandbox tests (real subprocesses, zero API spend); 55 tests total.

## Milestone 3 — core loop vs a mocked LM (zero spend)

- **The invariant is now enforced, not just intended.** `ContextObject.metadata()` is the *only* view of
  the payload the root ever gets (length + bounded head/tail; the middle is structurally hidden), and
  `context.payload()` goes to the sandbox, never to `messages`. The test plants a sentinel mid-document
  in a 56k-char `ctx` and asserts neither the full text nor the sentinel appears in any root message or
  logged prompt. Demo confirmed it at scale: root's largest message was ~1,958 chars against a 172k-char
  doc. This is the paper's whole point — an unbounded input fits a bounded root context — made testable.

- **Truncation is the second half of that guarantee.** A cell that `print(ctx[:10000])` still can't flood
  the root: stdout is truncated to 2,000 chars + `[truncated, total X chars]` before rejoining history.
  So the only context that ever reaches the root is (a) bounded metadata and (b) bounded REPL output —
  by construction.

- **FINAL as environment-resident output state works cleanly.** The model writes `answer["content"]=...;
  answer["ready"]=True` in a cell; the worker reads it off its namespace and surfaces `final_answer`;
  the loop returns it with reason `final`. No regex on the model's prose (rlm-minimal's bug), and
  `answer_content` lets us salvage a best-effort answer on budget/max-iters breaches.

- **Mocking the LM, not the machinery, is what makes zero-spend testing real.** `MockLM` scripts only the
  model's *text*; the real subprocess sandbox executes the emitted code, the real Meter prices synthetic
  usage, the real ledger enforces budgets, the real writer emits the trajectory. So the 13 loop tests
  exercise the actual integration (FINAL, delegation-is-metered, cost/sub-call/max-iter caps stopping
  gracefully with `budget_exceeded`, no-code nudge recovery) without a single API call.

- **Divergence from references:** rlm-minimal tests almost nothing and needs a live LM; we prove the loop
  + sandbox + metering + logging end-to-end offline. The `llm_query` budget guard (skip sub-calls once
  cost/sub-call/token caps trip, but not on max-iterations) is ours — it stops a single greedy cell from
  blowing the sub-call cap, which neither reference guards against.

## Milestone 4 — live smoke test (first real spend)

- **The estimate → approve → spend gate worked as designed.** Pre-flight `count_tokens` (free) put the
  200KB doc at ~46–53k tokens and the run at ~$0.13, under the $0.50 hard cap. Actual correct run:
  **$0.021, 3 iters, 0 sub-calls, 11s**. Total milestone spend across debugging: ~$0.17 — every run
  bounded by the budget guard, exactly the "never run away silently" property from M1.

- **Bug #1 — safety false-positive on synthetic data (`stop_reason: "refusal"`, category `bio`).** My
  first synthetic doc was random word-salad + "access code for section N" queries. The classifier refused
  it: partly the credential-sounding framing, but mainly the *low-coherence word salad itself* tripped a
  `bio` refusal (a clean sentence-based doc was fine). Fixes: (a) generate grammatical mundane prose, not
  random tokens; (b) use rlm-minimal's innocuous "magic number" framing. Lesson banked: benign test data
  can still trip classifiers — coherence and framing both matter. Also hardened the client/loop to treat
  a refusal as terminal (surface `stop_reason`) instead of silently spinning to max_iters.

- **Bug #2 — blind multi-block finalization (the important one).** The root wrote NINE `repl` blocks in a
  single turn — a grep that literally printed the answer, several `llm_query` chunk calls (one of which
  *correctly* returned 7463343), and a final `answer["ready"]=True` — all speculatively, without seeing
  any output. It concluded "no magic number" because it committed to the answer in the same turn it ran
  the code. The paradigm is *one cell → see output → react*; executing all blocks at once broke it. Fix:
  **execute only the first `repl` block per turn** (strict one-cell REPL) + prompt the model to write one
  block and wait. Result flipped from wrong (1 turn, 3 sub-calls, $0.06) to correct (3 turns, **0
  sub-calls**, $0.02) — grep found it, the model *read* the truncated stdout, and finished, never paying
  for the sub-LM. This is more faithful to the paper than rlm-minimal (which runs all blocks) and is a
  deliberate, documented divergence.

- **Real Anthropic wiring, confirmed.** `AnthropicClient` (prompt caching on the system block; all four
  usage fields → Meter) drops into the loop with zero loop changes (same `LMClient` protocol as MockLM).
  Note: our 3KB system prompt is below Sonnet 4.6's 2048-token cache minimum, so `cache_write/read` show
  0 — correct behavior, and the Meter reports it honestly rather than pretending caching happened.

- **RLM vs vanilla at this scale.** At 200KB (~50k tokens) the doc *fits* in one call, so vanilla (~$0.14)
  is viable and the correct RLM run ($0.02) won because grep+read short-circuited the sub-LM — a
  best-case. The paradigm's structural win is contexts that don't fit at all; this smoke test proves the
  machinery is correct and honestly metered, which is the milestone's actual goal.

## Milestone 5 — baselines + `compare`

- **A baseline is only fair if it's metered identically.** `vanilla_completion` (one stuffed call) runs
  through the *same* Meter / QueryLedger / RunWriter path as the RLM, role-tagged `"vanilla"`, so the
  cost/token numbers are apples-to-apples. The comparison isn't a story we tell — it's two ledgers from
  one pipeline.

- **Truncation is the honest axis of the comparison, not just cost.** Vanilla's weakness isn't price at
  small sizes (it's often *cheaper* to iterate less) — it's that a document past the window must be
  *dropped*. `vanilla_completion` flags `truncated=True` and tells the model its view is partial, and
  `compare` surfaces "vanilla had to DROP context; RLM read all of it." That's the real dividing line the
  paper is about: the RLM never discards input, vanilla must.

- **Where RLM wins flipped my intuition.** The mock/live numbers show RLM *cheaper* here ($0.01–0.02 vs
  ~$0.15) — but for a subtle reason: grep found the fact and the model read it from truncated stdout, so
  it paid for ~3 small root turns and skipped the whole 50k-token stuff. That's a retrieval best-case. For
  a synthesis question (needs the whole document), RLM would make many sub-LM passes and could cost *more*
  than vanilla while vanilla stays within the window — the eval harness (M6) is what will map cost-vs-
  quality across query types, rather than cheerleading a single lucky case.

- **Logs stay lean and safe.** Unlike the RLM (where the no-leak invariant matters), vanilla intentionally
  stuffs the full document — but we redact it from the trajectory log (`[document of N chars omitted]`) so
  a 200KB doc doesn't bloat `runs/`, keeping the cost sidecars the source of truth. 95 tests, all offline.

- **Live compare, clean data point.** After two fixes below, the real run on a 200KB doc: **RLM $0.0142
  (correct, 2 iters, 0 sub-calls) vs vanilla $0.1323 (correct, 1 call) — RLM ~9× cheaper** on a
  needle-in-haystack query, because grep+read finds the fact without ingesting the whole document. Both
  correct, so it's a genuine cost win here, not a quality one. (A synthesis query would tilt the other way.)

- **Two bugs the live compare exposed (both real, both fixed):**
  - *The RLM hallucinated.* On one run it printed only `ctx[:2000]` (head, no fact), then stated a made-up
    "3769" as prose without ever searching — it even wrote a fake "Output:" block predicting its own
    result. Fix: hardened the root prompt with explicit rules — never state a value you haven't seen
    printed, search with `re.finditer` before answering, don't fabricate output. Answer flipped to correct.
  - *Coherence, not just grammar, decides classifier refusals.* Vanilla stuffing refused even at 30KB —
    because the filler was grammatical but **semantically nonsensical** ("Nobody remembered when the pale
    baker glimmered nearby"); a large blob of nonsense trips a refusal. A real-English control answered
    fine. Fix: generate filler from a pool of genuinely coherent, meaningful sentences. This is the deeper
    version of the M4 word-salad lesson: the classifier reacts to *meaninglessness at volume*, and the RLM
    only ever sends small slices so it dodges what vanilla can't. Important for M6: eval docs must be
    coherent or vanilla can't run and the comparison collapses to "RLM works, vanilla refuses."

## Milestone 6 — eval harness (LLM-as-judge, cost-vs-quality)

- **The judge is metered like everything else, and split from string-match on purpose.** `judge_answer`
  runs a real (metered, role-priced) model call and returns `correct` (LLM judgment, tolerant of
  paraphrase/format) *and* `exact_match` (gold substring present). Keeping both visible means we can see
  where a cheap string check would have under- or over-counted vs the judge — the paper's answers are
  often prose, not exact tokens, so string-match alone isn't a fair scorer.

- **A harness turns anecdote into a table.** M4/M5 gave single lucky data points; `run_eval` runs every
  (item × method), judges each, and aggregates accuracy / avg-cost / avg-tokens / latency / judge-cost /
  truncation per method. Live result over 3 retrieval queries on a 60KB doc: **both 3/3 correct; RLM
  total $0.042 (avg $0.013, ~4.4k tok, 10s) vs vanilla $0.123 (avg $0.040, ~13k tok, 3s)** — RLM ~3×
  cheaper at equal quality, vanilla ~3× faster. That latency-vs-cost tradeoff is the real finding, and it
  only shows up because the numbers are collected systematically.

- **Where this points next (honest scope).** These are all *retrieval* (needle) queries, RLM's best case
  — grep+read short-circuits the sub-LM (0 sub-calls every time). The harness is built to also run
  *synthesis* queries (which force many sub-LM passes and would tilt cost toward vanilla); adding those
  item types is the natural way to map the full cost/quality frontier rather than just confirming the
  needle case. The machinery to measure it now exists and is metered end-to-end.

- **Divergence from references:** neither rlm-minimal nor rlm-official ships a cost-vs-quality eval with a
  metered judge; sanjaya has benchmark scripts but (per its own test) untrustworthy accounting. Our
  harness prices the judge and every method run through the same Meter, so the comparison table is
  trustworthy by construction. 105 tests, harness covered offline with a stateless mock responder.

## Milestone 7 — verify our JSONL renders in rlm-official's visualizer

- **The Milestone-0 bet paid off: we reuse their UI for free.** Ran rlm-official's *exact* `parseLogFile`
  (via `tsx`) against every trajectory we've written — RLM (`environment_type: "subprocess"`) and vanilla
  (`"none"`) alike. All parsed: config (root_model/backend/env), `computeMetadata` (iterations, code
  blocks, `totalSubLMCalls` from `rlm_calls`, `finalAnswer`, execution time, error flag). A synthetic
  trajectory with sub-calls confirmed the `rlm_calls` count path. Then `npm install` + `next dev` booted
  the app (Next 16) and served the visualizer at :3000 (200, "RLM Visualizer" in the HTML). So our
  from-scratch logger genuinely drives their front-end — no UI to build, exactly as decided in M0.

- **The compatibility was schema-deep, not luck.** It held because in M1 we matched their field names
  exactly (`rlm_calls` not `llm_calls`, the `type: "metadata"`/`"iteration"` split) and rode our cost
  fields as extra keys their parser ignores. The one gap was cosmetic — their header greps for
  `original query: "..."`, which our prompt didn't emit — so the context label fell back to a generic
  string. One-line prompt tweak (phrase the query as `The original query: "..."`) and the visualizer now
  shows the real question. That's the value of testing against the actual consumer, not just the spec.

- **Sidecars stay out of the UI by design.** Our `calls.jsonl` / `ledger.json` (raw metered records +
  summary — the source of truth for `rlm-lab report`) intentionally don't match the trajectory schema;
  the visualizer only ever loads the `rlm_*.jsonl` / `vanilla_*.jsonl` trajectory. Two audiences, two
  formats, one run directory.

## Project complete — all 7 milestones

Built the RLM paradigm from scratch with day-one cost metering: ported loop + subprocess sandbox
(`answer`-dict FINAL, one-cell-per-turn), a Meter/QueryLedger that prices all four Anthropic usage
components with hard budget guards, visualizer-compatible trajectory logging, a real Anthropic client
(caching + full usage), vanilla baseline + `compare`, a metered LLM-as-judge eval harness, and a `report`
CLI. 105 tests (nearly all zero-spend); ~$0.66 total live spend across smoke/compare/eval. Phase 2/3
(`ImageContext`/`VideoContext`, `@tool`) are stubbed so the loop and Meter don't change when they land.
