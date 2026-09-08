"""Core-loop tests against a MockLM (zero API spend).

These exercise the REAL sandbox + Meter + ledger + trajectory writer wired
together by ``rlm_completion`` — only the LM itself is mocked.
"""

from __future__ import annotations

import json


from rlm_lab.clients import MockLM
from rlm_lab.config import BudgetConfig, load_config
from rlm_lab.context import TextContext
from rlm_lab.ledger import BUDGET, ERROR, FINAL, MAX_ITERS
from rlm_lab.pricing import Usage
from rlm_lab.rlm import find_code_blocks, rlm_completion, truncate_output

ROOT = "claude-sonnet-4-6"
SUB = "claude-haiku-4-5-20251001"


def _cfg(tmp_path, **budget_kw):
    cfg = load_config()
    budget = BudgetConfig(**budget_kw) if budget_kw else cfg.budget
    return cfg.with_overrides(runs_dir=tmp_path, budget=budget)


def _root(responses, **kw):
    return MockLM(responses, model=ROOT, usage=Usage(input_tokens=1000, output_tokens=100), **kw)


def _sub(text="SUB-ANSWER"):
    return MockLM([], model=SUB, default=text, usage=Usage(input_tokens=500, output_tokens=50))


# --- helpers ---------------------------------------------------------------


def test_find_code_blocks_repl_and_python():
    text = "intro\n```repl\nprint(1)\n```\nmid\n```python\nx=2\n```\nend"
    assert find_code_blocks(text) == ["print(1)", "x=2"]


def test_find_code_blocks_none():
    assert find_code_blocks("no code here") == []


def test_truncate_output_marks_total():
    out = truncate_output("A" * 5000, max_chars=2000, marker="[truncated, total {total} chars]")
    assert len(out) < 2100
    assert "[truncated, total 5000 chars]" in out


def test_truncate_output_passthrough_when_short():
    assert truncate_output("hi", max_chars=100, marker="x") == "hi"


# --- FINAL protocol --------------------------------------------------------


def test_final_answer_via_answer_dict(tmp_path):
    ctx = "story a. The magic number is 8675309. story b." + " filler." * 500
    root = _root(
        [
            '```repl\nimport re\nm = re.search(r"magic number is (\\d+)", ctx)\n'
            'print("found", m.group(1) if m else None)\n```',
            '```repl\nanswer["content"] = m.group(1)\nanswer["ready"] = True\n```',
        ]
    )
    res = rlm_completion("What is the magic number?", ctx, _cfg(tmp_path),
                         root_client=root, sub_client=_sub())
    assert res.answer == "8675309"
    assert res.termination_reason == FINAL
    assert res.iterations == 2
    assert res.ledger.num_root_calls == 2
    assert res.budget_exceeded is False


# --- sub-LM delegation is metered -----------------------------------------


def test_sub_lm_delegation_metered_and_logged(tmp_path):
    root = _root(
        [
            '```repl\nprint(llm_query("summarize: " + ctx[:100]))\n```',
            '```repl\nanswer["content"] = "done"\nanswer["ready"] = True\n```',
        ]
    )
    sub = _sub("this chunk is about cats")
    res = rlm_completion("q", "some context text", _cfg(tmp_path),
                         root_client=root, sub_client=sub)
    assert res.ledger.num_sub_calls == 1
    assert res.ledger.sub_cost_usd > 0
    assert res.ledger.root_cost_usd > 0
    # The sub-call is logged in the trajectory's rlm_calls.
    lines = [json.loads(x) for x in open(res.trajectory_path)]
    iters = [x for x in lines if x["type"] == "iteration"]
    calls = iters[0]["code_blocks"][0]["result"]["rlm_calls"]
    assert calls[0]["response"] == "this chunk is about cats"
    assert calls[0]["cost_usd"] > 0


# --- the context-leak invariant (the one Sharad asked for) -----------------


def test_root_history_never_contains_full_context(tmp_path):
    sentinel = "ZQXJ_SECRET_MIDDLE_42"
    ctx = ("lorem " * 4000) + sentinel + (" ipsum " * 4000)  # ~56k chars, sentinel mid
    root = _root(
        [
            # Root inspects length + delegates a HEAD slice — never prints the middle.
            '```repl\nprint("length is", len(ctx))\n'
            's = llm_query("Summarize: " + ctx[:200])\nprint("summary len", len(s))\n```',
            '```repl\nanswer["content"] = "analyzed"\nanswer["ready"] = True\n```',
        ]
    )
    res = rlm_completion("Summarize the document.", TextContext(ctx),
                         _cfg(tmp_path), root_client=root, sub_client=_sub("a summary"))

    history = "\n".join(str(m["content"]) for m in res.root_messages)
    assert ctx not in history, "full context leaked into root history"
    assert sentinel not in history, "mid-document sentinel leaked into root history"
    # No single root message is anywhere near the size of the context.
    assert all(len(str(m["content"])) < len(ctx) // 2 for m in res.root_messages)

    # And the same must hold for every prompt actually logged to the trajectory.
    for line in open(res.trajectory_path):
        obj = json.loads(line)
        if obj["type"] == "iteration":
            for msg in obj["prompt"]:
                assert sentinel not in str(msg["content"])


def test_stdout_truncated_before_reentering_history(tmp_path):
    ctx = "".join(chr(65 + (i % 26)) for i in range(10000))  # 10k deterministic chars
    root = _root(
        [
            "```repl\nprint(ctx[:10000])\n```",  # try to dump 10k chars into history
            '```repl\nanswer["content"] = "x"\nanswer["ready"] = True\n```',
        ]
    )
    cfg = _cfg(tmp_path)
    res = rlm_completion("q", TextContext(ctx), cfg, root_client=root, sub_client=_sub())
    history = "\n".join(str(m["content"]) for m in res.root_messages)
    assert "truncated, total" in history  # truncation marker present
    # The full 10k dump did not survive — only ~max_stdout_chars of it did.
    assert ctx[:5000] not in history
    results_msg = res.root_messages[2]["content"]  # user turn after 1st exec
    assert len(results_msg) < cfg.truncation.max_stdout_chars + 300


# --- budget guards ---------------------------------------------------------


def test_cost_budget_stops_gracefully(tmp_path):
    root = _root([], default="```repl\nprint('still going')\n```")  # never finalizes
    cfg = _cfg(tmp_path, max_iterations=15, max_sub_calls=30, max_cost_usd=1e-6)
    res = rlm_completion("q", "ctx", cfg, root_client=root, sub_client=_sub())
    assert res.termination_reason == BUDGET
    assert res.budget_exceeded is True
    assert res.iterations == 1  # tripped after the first (already over the $ cap)
    assert "no final answer" in res.answer


def test_max_iterations_stops(tmp_path):
    root = _root([], default="```repl\nprint('loop')\n```")
    cfg = _cfg(tmp_path, max_iterations=2, max_sub_calls=30, max_cost_usd=999)
    res = rlm_completion("q", "ctx", cfg, root_client=root, sub_client=_sub())
    assert res.termination_reason == MAX_ITERS
    assert res.iterations == 2


def test_sub_call_cap_skips_further_delegation(tmp_path):
    # Root keeps delegating; the sub-call cap should make llm_query start refusing.
    root = _root([], default='```repl\nprint(llm_query("x"))\n```')
    cfg = _cfg(tmp_path, max_iterations=15, max_sub_calls=2, max_cost_usd=999)
    res = rlm_completion("q", "ctx", cfg, root_client=root, sub_client=_sub())
    assert res.ledger.num_sub_calls <= 2
    assert res.termination_reason in (BUDGET, MAX_ITERS)


# --- no-code recovery ------------------------------------------------------


def test_no_code_block_gets_nudge_then_recovers(tmp_path):
    root = _root(
        [
            "I will think about this but write no code.",
            '```repl\nanswer["content"] = "recovered"\nanswer["ready"] = True\n```',
        ]
    )
    res = rlm_completion("q", "ctx", _cfg(tmp_path), root_client=root, sub_client=_sub())
    assert res.answer == "recovered"
    assert res.termination_reason == FINAL
    history = "\n".join(str(m["content"]) for m in res.root_messages)
    assert "no ```repl``` code block" in history


# --- trajectory shape ------------------------------------------------------


def test_trajectory_written_with_metadata_and_iterations(tmp_path):
    root = _root(['```repl\nanswer["content"]="a"\nanswer["ready"]=True\n```'])
    res = rlm_completion("q", "ctx", _cfg(tmp_path), root_client=root, sub_client=_sub())
    lines = [json.loads(x) for x in open(res.trajectory_path)]
    assert lines[0]["type"] == "metadata"
    assert lines[0]["root_model"] == ROOT
    assert any(x["type"] == "iteration" for x in lines)


def test_only_first_code_block_per_turn_executes(tmp_path):
    # A turn with two blocks: only the first runs; the second (which would set the
    # answer) must NOT execute this turn, and the model is told to slow down.
    root = _root(
        [
            '```repl\nx = 111\nprint("first")\n```\n'
            '```repl\nanswer["content"] = "TOO SOON"\nanswer["ready"] = True\n```',
            '```repl\nprint(x)\nanswer["content"] = str(x)\nanswer["ready"] = True\n```',
        ]
    )
    res = rlm_completion("q", "ctx", _cfg(tmp_path), root_client=root, sub_client=_sub())
    assert res.answer == "111"  # NOT "TOO SOON" — 2nd block didn't run in turn 1
    assert res.iterations == 2
    history = "\n".join(str(m["content"]) for m in res.root_messages)
    assert "only the FIRST code block" in history


def test_refusal_is_terminal_not_a_15_iteration_spin(tmp_path):
    # A refusing root must stop after ONE iteration, not loop to max_iters.
    root = MockLM([], model=ROOT, default="", stop_reason="refusal",
                  usage=Usage(input_tokens=1000, output_tokens=1))
    res = rlm_completion("q", "ctx", _cfg(tmp_path), root_client=root, sub_client=_sub())
    assert res.termination_reason == ERROR
    assert res.iterations == 1
    assert "refusal" in res.answer


def test_write_trajectory_false_skips_file(tmp_path):
    root = _root(['```repl\nanswer["content"]="a"\nanswer["ready"]=True\n```'])
    res = rlm_completion("q", "ctx", _cfg(tmp_path), root_client=root,
                         sub_client=_sub(), write_trajectory=False)
    assert res.trajectory_path is None
    assert res.termination_reason == FINAL
