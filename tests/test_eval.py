"""Tests for the eval harness (dataset, judge, harness) — zero spend."""

from __future__ import annotations

from rlm_lab.clients import MockLM
from rlm_lab.config import load_config
from rlm_lab.eval import (
    EvalItem,
    items_from_document,
    judge_answer,
    load_items,
    render_eval,
    run_eval,
    write_items,
)
from rlm_lab.eval.harness import EvalReport, EvalRow, MethodSummary
from rlm_lab.pricing import ModelPrice, Pricing, Usage
from rlm_lab.synthetic import generate_document

ROOT = "claude-sonnet-4-6"
SUB = "claude-haiku-4-5-20251001"
JUDGE = "claude-sonnet-4-6"


def _pricing():
    return Pricing({JUDGE: ModelPrice(input=3.0, output=15.0, cache_write=3.75, cache_read=0.30)})


def _cfg(tmp_path):
    return load_config().with_overrides(runs_dir=tmp_path)


# --- dataset ---------------------------------------------------------------


def test_dataset_roundtrip(tmp_path):
    items = [EvalItem("q1", "a1"), EvalItem("q2", "42")]
    p = tmp_path / "items.jsonl"
    write_items(items, p)
    loaded = load_items(p)
    assert loaded == items


def test_items_from_document():
    doc = generate_document(target_bytes=10_000, num_facts=2, seed=0)
    items = items_from_document(doc)
    assert len(items) == 2
    assert items[0].gold_answer == doc.facts[0].gold_answer
    assert "magic number" in items[0].query


# --- judge -----------------------------------------------------------------


def test_judge_correct_verdict():
    j = MockLM(["CORRECT\nThe candidate states the right number."], model=JUDGE,
               usage=Usage(input_tokens=100, output_tokens=10))
    v = judge_answer("What is the magic number?", "7463343",
                     "The magic number is 7463343.", client=j, pricing=_pricing())
    assert v.correct is True
    assert v.exact_match is True  # gold appears in candidate
    assert v.cost_usd > 0
    assert "right number" in v.reason


def test_judge_incorrect_verdict():
    j = MockLM(["INCORRECT\nThe candidate gives the wrong value."], model=JUDGE,
               usage=Usage(input_tokens=100, output_tokens=10))
    v = judge_answer("q", "7463343", "The answer is 3769.", client=j, pricing=_pricing())
    assert v.correct is False
    assert v.exact_match is False


def test_judge_tolerates_paraphrase_with_no_exact_match():
    # Judge says correct even though the gold string isn't literally present.
    j = MockLM(["CORRECT\nSame meaning."], model=JUDGE,
               usage=Usage(input_tokens=50, output_tokens=5))
    v = judge_answer("Who won?", "the home team", "The hosts were victorious.",
                     client=j, pricing=_pricing())
    assert v.correct is True
    assert v.exact_match is False  # judge caught what string-match would miss


# --- harness ---------------------------------------------------------------


def _root_responder(messages, system):
    # RLM turns get a finishing repl block; vanilla gets a plain answer.
    if system and "Recursive Language Model" in system:
        return '```repl\nanswer["content"] = "found it"\nanswer["ready"] = True\n```'
    return "The document's answer is 7463343."


def test_run_eval_both_methods(tmp_path):
    doc = generate_document(target_bytes=8_000, num_facts=2, seed=0)
    items = items_from_document(doc)
    root = MockLM(_root_responder, model=ROOT, usage=Usage(input_tokens=800, output_tokens=60))
    sub = MockLM([], model=SUB, default="n/a", usage=Usage(input_tokens=1, output_tokens=1))
    judge = MockLM([], model=JUDGE, default="CORRECT\nok", usage=Usage(input_tokens=80, output_tokens=8))

    report = run_eval(doc.text, items, _cfg(tmp_path), root_client=root, sub_client=sub,
                      judge_client=judge, methods=("rlm", "vanilla"))

    assert len(report.rows) == 4  # 2 items x 2 methods
    assert report.per_method["rlm"].accuracy == 1.0
    assert report.per_method["vanilla"].accuracy == 1.0
    assert report.per_method["rlm"].total_judge_cost > 0
    # Vanilla should be more expensive per query here (stuffs the doc).
    assert report.per_method["vanilla"].total_method_cost > 0


def test_run_eval_reflects_incorrect_judge(tmp_path):
    doc = generate_document(target_bytes=6_000, num_facts=1, seed=0)
    items = items_from_document(doc)
    root = MockLM(_root_responder, model=ROOT, usage=Usage(input_tokens=500, output_tokens=40))
    sub = MockLM([], model=SUB, default="n/a")
    judge = MockLM([], model=JUDGE, default="INCORRECT\nwrong", usage=Usage(input_tokens=50, output_tokens=5))
    report = run_eval(doc.text, items, _cfg(tmp_path), root_client=root, sub_client=sub,
                      judge_client=judge, methods=("rlm",))
    assert report.per_method["rlm"].accuracy == 0.0


# --- rendering / summaries -------------------------------------------------


def test_method_summary_properties():
    s = MethodSummary("rlm", n=4, n_correct=3, total_method_cost=0.04,
                      total_judge_cost=0.008, total_tokens=4000, total_latency_s=32.0, n_truncated=1)
    assert s.accuracy == 0.75
    assert s.total_cost == 0.048
    assert s.avg_method_cost == 0.01
    assert s.avg_tokens == 1000
    assert s.avg_latency_s == 8.0


def test_render_eval_contains_methods_and_marks():
    report = EvalReport(
        rows=[
            EvalRow("q", "rlm", "7463343", "7463343", True, True, 0.01, 0.002, 4000, 3, 0, 8.0,
                    False, "final", "ok"),
            EvalRow("q", "vanilla", "wrong", "7463343", False, False, 0.13, 0.002, 44000, 1, 0,
                    3.0, True, "final", "bad"),
        ],
        per_method={
            "rlm": MethodSummary("rlm", 1, 1, 0.01, 0.002, 4000, 8.0, 0),
            "vanilla": MethodSummary("vanilla", 1, 0, 0.13, 0.002, 44000, 3.0, 1),
        },
    )
    out = render_eval(report)
    assert "cost vs quality" in out
    assert "rlm" in out and "vanilla" in out
    assert "✓" in out and "✗" in out
    assert "[TRUNCATED]" in out


def test_render_empty():
    assert "No eval rows" in render_eval(EvalReport())
