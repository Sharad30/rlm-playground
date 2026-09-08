# REFERENCE_NOTES.md

Study of the three reference repos for **rlm-lab** (Milestone 0). Written before any
project code. Repos are cloned under `references/` (gitignored). Line references are to the
commits cloned on 2026-07-05.

**Paradigm recap.** RLM (Zhang, Kraska, Khattab — arXiv:2512.24601): the full input never
enters the root LM's context. It lives as a variable in a persistent REPL. The root sees only
metadata + a query, and *writes Python* that we execute; inside that Python it can call a
sub-LM (`llm_query`) over slices of the data. The root decides its own recursion/chunking. A
symbolic handle (`context`/`answer`) replaces stuffing the raw text into the prompt.

---

## 1. `rlm-minimal` — our loop/REPL skeleton

Two layers: a **root** (`RLM_REPL`, `rlm/rlm_repl.py`) that only ever writes Python, and a
**REPL** (`REPLEnv`, `rlm/repl.py`) holding `context` + an injected `llm_query`. Single provider
(OpenAI Chat Completions). **No cost/token metering at all** — explicitly stripped (stubs:
`OpenAIClient.__init__` "Implement cost tracking logic here", `cost_summary()` raises
`NotImplementedError` in `RLM_REPL`, `Sub_RLM`, and `REPLEnv`). `response.usage` is never read.

### The loop (`rlm_repl.py:84-121`)
```python
for iteration in range(self._max_iterations):
    response = self.llm.completion(self.messages + [next_action_prompt(query, iteration)])
    code_blocks = utils.find_code_blocks(response)          # ```repl ... ``` blocks
    if code_blocks is not None:                             # always true; [] when none
        self.messages = utils.process_code_execution(response, self.messages,
                                                      self.repl_env, ...)
    final_answer = utils.check_for_final_answer(response, self.repl_env, self.logger)
    if final_answer:
        return final_answer
# fallback: one more completion with a "give the final answer now" prompt
```
Key facts to preserve when porting:
- **The root never receives `context`.** History = `[system_prompt]` + per-iteration user
  messages of the form `"Code executed:\n```python\n{code}```\n\nREPL output:\n{result}"`.
  This is exactly the invariant we must test (root history ⊄ full `ctx`).
- The `next_action_prompt` is appended *transiently* for the call, not persisted.
- **stdout truncation into history**: rlm-minimal caps the appended output at **100 000 chars**
  (`utils.add_execution_result_to_messages`). Its *display* logger (`repl_logger.py`) truncates
  at **2 000** with a `[TRUNCATED n characters]` marker — the number our spec adopts. → We use a
  tight **2 000-char** history truncation with a `[truncated, total X chars]` marker (our choice,
  not rlm-minimal's 100k). See LEARNING_NOTES divergence note.

### FINAL signal (rlm-minimal's version — we do NOT copy this)
`utils.find_final_answer` regexes the raw response at line start:
`^\s*FINAL\((.*?)\)` and `^\s*FINAL_VAR\((.*?)\)` (MULTILINE|DOTALL). `FINAL(x)` returns `x`;
`FINAL_VAR(name)` returns `str(repl_env.locals[name])`. **Bug worth noting:** these fire even if
`FINAL(...)` appears inside a ```` ```repl ```` block or in prose — no guard. We replace this with
rlm-official's answer-dict (below).

### Sub-LM injection + the recursion swap point (`repl.py:169-194`)
```python
def llm_query(prompt: str) -> str:
    return self.sub_rlm.completion(prompt)      # closure over the sub-LM object
self.globals['llm_query'] = llm_query           # placed in REPL globals -> callable from exec'd code
```
`self.sub_rlm = Sub_RLM(model=recursive_model)` with comment *"Change this to support more
depths"* and *"This could also be just the RLM itself!"*. **This is the depth-1 → depth-N swap:**
replace the `Sub_RLM` (single completion) with a nested `RLM_REPL` and `llm_query` becomes a full
recursive RLM call. We must design our injected function so the callable is configurable (a
depth-parameterized factory), not hardcoded.

### REPL internals (`repl.py`)
- Persistent namespace via `self.globals` (curated `__builtins__`) + `self.locals` (new vars
  written back after each exec, `repl.py:339-341`).
- stdout captured by swapping `sys.stdout`/`sys.stderr` to `io.StringIO()` under a lock.
- **Not a security sandbox**: allows `__import__` and `open`; blocks `eval/exec/compile/input`.
- **No execution timeout** on REPL code (only the network call has `timeout=300`). We add one.
- `depth` param is stored but unused (recursion is a no-op unless you swap `sub_rlm`).

### Root system prompt (`rlm/utils/prompts.py`, `REPL_SYSTEM_PROMPT`) — strategy hints to steal
1. "peek": inspect `context` first, decide a chunking strategy.
2. "chunk → delegate": break into chunks, `llm_query` per chunk into buffers.
3. "synthesize": `llm_query` over the joined buffers to produce the final answer.
4. Only truncated stdout is visible → use `llm_query` on variables instead of printing them.
5. Sub-LMs are big (~500K chars) → batch generously (e.g. 10 docs/call).
6. FINAL must be prose, not inside code (their constraint; ours differs — see below).

### Entry point (`main.py`)
`RLM_REPL(model, recursive_model, max_iterations, enable_logging).completion(context, query) -> str`.
NIAH demo builds a 1M-line string with a planted "magic number". This is the template for our
synthetic ~200KB smoke-test document.

---

## 2. `rlm-official` — env interface, client shape, logging schema, FINAL mechanism

Multi-backend, production-leaning. We port *interfaces and the JSONL schema*, not the code.

### 2a. Environment abstraction (`rlm/environments/`)
`BaseEnv(ABC)` exposes **three** abstract methods (no `reset`/`close` in the ABC — cleanup is by
convention + context-manager `__enter__/__exit__/__del__`):
```python
def setup(self) -> None
def load_context(self, context_payload: dict | list | str) -> None
def execute_code(self, code: str) -> REPLResult      # REPLResult: stdout, stderr, locals,
                                                     # execution_time, rlm_calls, final_answer
```
Concrete envs (`local`, `ipython`, `docker`, `e2b`, `modal`, `prime`, `daytona`) all implement the
same three. Two optional `@runtime_checkable` Protocols layer capabilities:
`SupportsCustomTools` (`custom_tools: dict`) and `SupportsPersistence` (multi-turn:
`add_context`, `get_context_count`, `add_history`, …). **Our Phase-1 `Sandbox` protocol mirrors
this**: `setup()`, `load_context(payload)`, `execute_code(code) -> ExecResult`, `cleanup()`.

**IPython subprocess mode — the hard-timeout + isolation pattern we imitate:**
- Isolation: user code runs in a *separate* process (`ipykernel` kernel via `jupyter_client`); the
  parent talks to it over a length-prefixed (4-byte) JSON TCP protocol. `REPLResult.locals` is `{}`
  in subprocess mode (namespace not round-tripped).
- Hard cell timeout (`ipython_repl.py:1327-1345`): `kc.execute_interactive(code, timeout=...)`
  raises `TimeoutError`; on timeout it calls `km.interrupt_kernel()` (SIGINT), preserving the
  kernel so the namespace survives. `allow_stdin=False`.
- In-process fallback uses `signal.setitimer(ITIMER_REAL, timeout)` + a `SIGALRM` handler (Unix,
  main thread only).
- Reentrancy guards raise if exec'd code tries to call back into the same REPL.

→ **Our Phase-1 choice** (see reuse table): a persistent Python **subprocess** (namespace isolated
from parent) running an exec loop, with a **per-cell hard timeout via `SIGALRM` inside the
subprocess** (interrupt the cell, keep the process/namespace). Simpler than a full jupyter kernel,
same guarantees (isolation + hard timeout + persistence). The `Sandbox` protocol lets us later drop
in rlm-official's Docker/IPython env unchanged.

### 2b. Client abstraction (`rlm/clients/base_lm.py`, `anthropic.py`)
`BaseLM(ABC)`: `completion(prompt) -> str`, `acompletion`, `get_usage_summary()`,
`get_last_usage() -> ModelUsageSummary`. Tokens are a **side channel**: `completion` returns text;
the handler reads `get_last_usage()` right after. `_prepare_messages` pulls any `{"role":"system"}`
out into Anthropic's separate `system` param; response text = `response.content[0].text`.

**Two gaps we must fix in our own client:**
- **No prompt caching.** No `cache_control`/`ephemeral` anywhere in the repo. We add
  `cache_control: {"type":"ephemeral"}` on the root system prompt.
- **Cache tokens dropped.** `_track_cost` reads only `response.usage.input_tokens` /
  `.output_tokens`. `cache_read_input_tokens` and `cache_creation_input_tokens` are **never read**,
  so cached reads silently vanish from accounting. Our `Meter` reads all four fields.
- Anthropic/Gemini/Azure clients report **no USD cost** — only the OpenAI/OpenRouter client fills
  `total_cost` (from `usage.cost`). So rlm-official's `max_budget` USD cap is a **no-op with
  Claude** (`total_cost` stays `None`). This is the strongest justification for owning metering.

### 2c. Logger + trajectory JSONL schema (`rlm/logger/rlm_logger.py`) — WE MATCH THIS
**One `.jsonl` file per run**, appended line-by-line. Filename:
`{name}_{YYYY-MM-DD_HH-MM-SS}_{uuid8}.jsonl`. Two record kinds:

**(a) metadata header (one per run):**
```json
{"type":"metadata","timestamp":"<iso>","root_model":"...","max_depth":3,"max_iterations":10,
 "backend":"anthropic","backend_kwargs":{...},"environment_type":"local",
 "environment_kwargs":{},"other_backends":null}
```
**(b) iteration line (one per root turn):**
```json
{"type":"iteration","iteration":1,"timestamp":"<iso>",
 "prompt":[{"role":"system","content":"..."},{"role":"user","content":"..."}],
 "response":"assistant text with ```repl``` blocks",
 "code_blocks":[
   {"code":"print(len(context))",
    "result":{"stdout":"...","stderr":"","locals":{"context":"..."},
              "execution_time":0.012,
              "rlm_calls":[{"root_model":"...","prompt":"...","response":"...",
                            "usage_summary":{"model_usage_summaries":
                               {"<model>":{"total_calls":1,"total_input_tokens":100,
                                           "total_output_tokens":50}}},
                            "execution_time":1.5}],
              "final_answer":null}}],
 "final_answer":null,"iteration_time":2.34}
```
Exact field names (do not rename): top-level `type,iteration,timestamp,prompt,response,
code_blocks,final_answer,iteration_time`; `code_blocks[].{code,result}`; `result.{stdout,stderr,
locals,execution_time,rlm_calls,final_answer}` — note the emitted key is **`rlm_calls`** (not
`llm_calls`); `rlm_calls[].{root_model,prompt,response,usage_summary,execution_time}` (+ optional
`metadata`,`error`); `usage_summary.model_usage_summaries.<model>.{total_calls,total_input_tokens,
total_output_tokens}` (+ optional `total_cost`). `locals` values are JSON-sanitized (non-primitives
become string reprs).

### 2d. Visualizer parser (`visualizer/src/lib/parse-logs.ts`, `types.ts`) — compatibility rules
- Expects a **single JSONL string**, split on `\n`; each line `JSON.parse`d in a try/catch
  (bad lines are logged and skipped). No filename convention enforced by the parser.
- Routing: line with `type === "metadata"` → config; **every other line is treated as an
  iteration** (it does *not* check `type === "iteration"`).
- Fields actually read: `iter.code_blocks[].result.{stderr,rlm_calls,execution_time,
  locals.context}`, `iter.iteration_time` (falls back to summing block times), `iter.final_answer`
  (accepts `string`, `[string,string]` tuple → `[1]`, or `null`), `iter.prompt` as a
  `{role,content}[]` for a context-question regex heuristic.
- **Extra/unknown fields are tolerated** (structural interfaces). → **Our cost fields ride along as
  extra keys** on each record (e.g. `result.cost`, a top-level `ledger`), and the visualizer
  ignores them. Fallback if any field ever breaks it: write a sidecar `*.cost.jsonl`.
- Caveat: `types.ts` declares `prompt_tokens`/`completion_tokens` on subcalls but the logger never
  emits them and the parser never reads them — aspirational, safe to ignore.

### 2e. FINAL-answer mechanism (current, post-v0.1.2) — WE MATCH THIS
An **`answer` dict sentinel inside the REPL**, not a `FINAL(...)`/`final_answer()` function.
The REPL pre-populates `answer = {"content": "", "ready": False}` (a subclassed dict whose
`__setitem__` fires a callback when `ready` flips truthy). The model finishes by writing, from
inside a ```` ```repl ```` block:
```python
answer["content"] = "your final answer here"
answer["ready"] = True
```
The env surfaces it on `REPLResult.final_answer`; the loop (`rlm/core/rlm.py:413-453`) scans each
executed block for a non-None `final_answer` and returns it. `answer` is a reserved name, restored
after every cell so the model can't clobber it. Prompt text: *"The REPL exposes an `answer` dict …
submit your final answer from inside a ```repl``` block … The run terminates as soon as
`answer['ready']` is set to True … Do NOT set `answer['ready'] = True` until you have actually
completed the task."* This is genuine environment-resident state (paper concept), so we adopt it.

### 2f. Types & handler
`REPLResult(stdout, stderr, locals, execution_time, rlm_calls, final_answer=None)`;
`RLMIteration(prompt, response, code_blocks, final_answer, iteration_time)`;
`RLMMetadata(root_model, max_depth, max_iterations, backend, backend_kwargs, environment_type,
environment_kwargs, other_backends)`; `ModelUsageSummary(total_calls, total_input_tokens,
total_output_tokens, total_cost=None)`. `lm_handler.py` is a TCP server routing LM calls by
`(model, depth)` — more than we need at depth 1, but the `(model, depth)` routing idea informs our
recursion design.

---

## 3. `sanjaya` — Phase 2/3 ergonomics (borrow interfaces, not logic)

RLM-inspired, multimodal. README says validation is in progress; its own
`tests/test_token_cost_accounting.py` **asserts the cost accounting is broken** (batched calls
under-report tokens 30-40%). So: borrow *interface shapes*, build metering ourselves.

### 3a. Agent API — the ergonomics we adopt
```python
Agent(model=..., sub_model=..., vision_model=..., caption_model=..., critic_model=...,
      fallback_model=..., max_iterations=8, max_depth=1, max_budget_usd=None, max_timeout_s=None)
agent.use(toolkit_or_tool)                       # chainable registration -> self
agent.ask(question, *, context=None, video=None, subtitle=None,
          document: str|list[str]=None, image: str|list[str]=None) -> Answer
```
- **Per-role model specs on one object** (root/sub/vision/caption/critic/fallback) — clean and
  swappable. We adopt this for our single config block so Phase 2/3 add roles without touching the
  loop.
- **`ask(...)` with per-modality kwargs that auto-register the matching toolkit** — our
  `lab.ask(query, document=/images=/video=)` target.
- Return `Answer(text, data, evidence[], iterations, cost_usd, input_tokens, output_tokens,
  wall_time_s, trace_id)` — maps almost 1:1 onto our `RLMResult` + `QueryLedger`.
- Their loop adds a **critic gate**, **history compaction**, **budget/timeout**, and bounded
  `rlm_query` recursion (`max_depth>1`). We defer critic/compaction; we build budget/timeout now.

### 3b. `@tool` registration (`tools/base.py`)
```python
def tool(fn):                       # introspects signature + Google-style docstring
    ...                             # -> Tool(name=fn.__name__, description=<doc>,
                                    #         parameters={param: ToolParam(type_hint, default, desc)},
                                    #         return_type=..., fn=fn)
```
`ToolRegistry.build_external_functions()` → `{name: fn}` injected into the REPL so code calls tools
by bare name; `generate_tool_docs()` emits `` - `name(param: type = default) -> ret` `` lines into
the system prompt. `Toolkit` ABC lifecycle: `tools()`, `setup(context)`, `teardown()`,
`get_state()`, `build_evidence()`, `prompt_section()`.
- **Caveat (validation-in-progress bites):** the `@tool` *method-decorator* path is defined but
  **never used with `@`-syntax** anywhere in `src/`; all real tools use a manual `Tool(...)`
  factory. We borrow the introspection idea but actually wire `@tool` and cover it with a test.

### 3c. Video/image tool shapes (Phase 2/3 stub signatures to mirror)
Design idea: **progressive temporal windowing** + a **two-mode vision surface**.
- `get_video_info() -> {duration_s,width,height,codec,file_size_mb}`
- `search_transcript(query, top_k=5) -> [{text,start_s,end_s,score}]`  (search-only; never dumped)
- `list_windows(question=None, top_k=None, window_size_s=45) -> [ranked windows]` (skips visited)
- `extract_clip(*, window_id=None, start_s=None, end_s=None) -> {clip_id,clip_path,start_s,end_s,frame_paths}`
- `sample_frames(*, clip_id=None, clip_path=None, max_frames=8) -> [frame_path]`
- `caption_frames(clip_id, prompt=None) -> ["[12.5s] ...", ...]`  (cheap, batched → feed to `llm_query`)
- `vision_query(prompt=None, clip_id=None, frame_paths=None) -> str`  (expensive, targeted VLM)
- Image analogues: `list_images`, `get_image_info` (EXIF), `vision_query[_batched]`,
  `crop_region(image_id, region_description)` (registers the crop as a **new queryable image_id** —
  recursive zoom), `search_images` (lazy caption + BM25).
Our `ImageContext`/`VideoContext` stubs mirror these signatures (`vlm_query(image, prompt)`,
`sample_frames(t0,t1,n)`, `sample_frames`+caption via sub-VLM). Note sanjaya samples across a clip;
our stub keeps the paper-friendly `sample_frames(t0,t1,n)` explicit-window shape.

### 3d. Provider config + justfile
`settings.py` = pydantic-settings from `.env` (`openrouter_api_key` primary, plus openai/anthropic/
moondream). Models chosen per-role via provider-prefixed strings (`"openrouter:..."`), no config
file. `just` targets: `dev`, `api`, `ui`, `video-qna`, `subtitles`, `demo`, `demo-images`,
`video-trace`. We adopt a `justfile` with our own targets (setup, test, lint, ask, compare,
report, smoke, eval).

---

## Reuse decisions (challenge welcome before Milestone 1)

| Component | Source | Justification |
|---|---|---|
| **Core loop** | **Port from rlm-minimal**, adapted | Cleanest skeleton; we own/type/test every line. Keep its history-building invariant (root never sees `ctx`). |
| **FINAL mechanism** | **rlm-official `answer` dict** (not rlm-minimal's regex) | You asked to match current official; it's env-resident state (paper concept) and avoids rlm-minimal's fire-inside-code bug. |
| **REPL / sandbox** | **Ours**, protocol mirroring rlm-official `BaseEnv` | Phase-1 = persistent **subprocess** (namespace isolated) + per-cell **`SIGALRM` hard timeout** + restricted imports, mirroring ipython subprocess mode. Protocol (`setup/load_context/execute_code/cleanup`) lets us later swap in their Docker/IPython env. |
| **Sub-LM injection** | **Port from rlm-minimal**, generalized | Inject `llm_query` closure into REPL globals; make the callable a depth-parameterized factory so `Sub_LM`→nested-RLM swap gives real recursion. |
| **Anthropic client** | **Ours**, mirroring rlm-official `BaseLM` shape | Thin wrapper on `anthropic` SDK; **add** prompt caching + read all 4 usage fields (input/output/cache_read/cache_creation) — both missing in rlm-official. |
| **Metering / budgets / pricing / report CLI** | **Ours from scratch** | rlm-minimal stripped it; rlm-official's USD cap is a no-op for Claude; sanjaya's own test proves its accounting under-counts. This is the piece we most need to own. |
| **Trajectory logging** | **Ours**, JSONL **compatible with rlm-official visualizer** | Emit `type:"metadata"` + `type:"iteration"` records in one `.jsonl`; cost fields ride as tolerated extra keys (sidecar as fallback). Reuse their `visualizer/` (`npm run dev`) instead of building UI. |
| **Truncation** | **Ours** (2 000 chars + `[truncated, total X chars]`) | Tighter than rlm-minimal's 100k history cap; matches its 2 000 display cap and your spec. |
| **CLI / config / `.env-example` / justfile** | **Ours**, ergonomics from sanjaya | `lab.ask(query, document=/images=/video=)`, per-role model specs, `@tool` decorator (actually wired + tested, unlike sanjaya). |
| **Phase 2/3 context + video tools** | **Stubs mirroring sanjaya** | Borrow `sample_frames`/`vlm_query`/`caption_frames`/`extract_clip` signatures; Core loop + Meter must not change when these land. |
| **Recursion (depth>1)** | **Design now, defer impl** | rlm-minimal swap point + rlm-official `(model,depth)` routing; Phase-1 runs depth-1 sub-LM but the injection is depth-ready. |

**Where I diverge from your starting position:** only additions, no reversals — (1) FINAL uses the
`answer` dict, not `FINAL(...)`; (2) sandbox timeout is `SIGALRM`-in-subprocess (not a jupyter
kernel) for simplicity with equal guarantees; (3) adopt sanjaya's per-role model specs in the one
config block; (4) actually wire+test the `@tool` decorator that sanjaya left unvalidated.

**Open question for you before Milestone 1:** confirm default models `root=claude-sonnet-4-6`,
`sub=claude-haiku-4-5-20251001`. I'll verify current Anthropic pricing against the `claude-api`
skill when I populate `pricing.toml` (with a "VERIFY" comment as you asked).
