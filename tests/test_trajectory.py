"""Tests for the visualizer-compatible trajectory writer."""

from __future__ import annotations

import json

from rlm_lab.ledger import QueryLedger
from rlm_lab.config import BudgetConfig
from rlm_lab.meter import CallRecord
from rlm_lab.trajectory import (
    CodeBlock,
    ExecResult,
    RLMIteration,
    RLMMetadata,
    RunWriter,
    SubCallLog,
    _serialize_value,
)


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_writer_emits_metadata_then_iterations(tmp_path):
    w = RunWriter(tmp_path, stamp="2026-07-05_00-00-00")
    w.write_metadata(RLMMetadata(root_model="claude-sonnet-4-6", max_depth=1, max_iterations=15))
    w.write_iteration(
        RLMIteration(
            prompt=[{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}],
            response="```repl\nprint(len(ctx))\n```",
            code_blocks=[
                CodeBlock(
                    code="print(len(ctx))",
                    result=ExecResult(
                        stdout="1234\n",
                        rlm_calls=[
                            SubCallLog(
                                root_model="claude-haiku-4-5-20251001",
                                prompt="summarize",
                                response="ok",
                                usage_summary={"model_usage_summaries": {}},
                                execution_time=1.5,
                                cost_usd=0.001,
                            )
                        ],
                        cost_usd=0.001,
                    ),
                )
            ],
            cost_usd=0.01,
        )
    )
    records = _read_jsonl(w.trajectory_path)
    assert records[0]["type"] == "metadata"
    assert records[0]["root_model"] == "claude-sonnet-4-6"
    assert records[1]["type"] == "iteration"
    assert records[1]["iteration"] == 1  # 1-based


def test_schema_field_names_match_rlm_official(tmp_path):
    """The critical compatibility check: exact field names incl. `rlm_calls`."""
    w = RunWriter(tmp_path, stamp="s")
    w.write_iteration(
        RLMIteration(
            prompt=[{"role": "user", "content": "q"}],
            response="r",
            code_blocks=[
                CodeBlock(
                    code="x=1",
                    result=ExecResult(stdout="", rlm_calls=[]),
                )
            ],
        )
    )
    it = _read_jsonl(w.trajectory_path)[0]
    # Top-level iteration fields the visualizer reads.
    for key in ("type", "iteration", "timestamp", "prompt", "response", "code_blocks",
                "final_answer", "iteration_time"):
        assert key in it, f"missing iteration key {key}"
    result = it["code_blocks"][0]["result"]
    # Must be `rlm_calls`, NOT `llm_calls`.
    for key in ("stdout", "stderr", "locals", "execution_time", "rlm_calls", "final_answer"):
        assert key in result, f"missing result key {key}"
    assert "llm_calls" not in result


def test_cost_fields_are_extra_and_omitted_when_none(tmp_path):
    w = RunWriter(tmp_path, stamp="s")
    # No cost set anywhere -> no cost_usd keys (visualizer sees a clean rlm-official doc).
    w.write_iteration(
        RLMIteration(prompt=[], response="r", code_blocks=[CodeBlock("x", ExecResult())])
    )
    it = _read_jsonl(w.trajectory_path)[0]
    assert "cost_usd" not in it
    assert "cost_usd" not in it["code_blocks"][0]["result"]


def test_sidecars_written(tmp_path):
    w = RunWriter(tmp_path, stamp="s")
    rec = CallRecord(
        timestamp="2026-07-05T00:00:00+00:00",
        role="root",
        model="m",
        input_tokens=1,
        output_tokens=2,
        cache_read_tokens=0,
        cache_write_tokens=0,
        latency_ms=5.0,
        cost_usd=0.001,
    )
    w.write_call(rec)
    ledger = QueryLedger("q", BudgetConfig())
    ledger.add_call(rec)
    ledger.finish("final")
    w.write_ledger(ledger.summary())

    assert w.calls_path.exists()
    assert _read_jsonl(w.calls_path)[0]["cost_usd"] == 0.001
    summary = json.loads(w.ledger_path.read_text())
    assert summary["query_id"] == "q"
    assert summary["termination_reason"] == "final"


def test_serialize_value_handles_non_primitives():
    assert _serialize_value(5) == 5
    assert _serialize_value("x") == "x"
    assert _serialize_value([1, "a"]) == [1, "a"]
    assert _serialize_value({"k": 1}) == {"k": 1}
    assert isinstance(_serialize_value(object()), str)  # repr fallback


def test_locals_serialized_without_error(tmp_path):
    w = RunWriter(tmp_path, stamp="s")
    w.write_iteration(
        RLMIteration(
            prompt=[],
            response="r",
            code_blocks=[CodeBlock("x", ExecResult(locals={"ctx": "big text", "fn": len}))],
        )
    )
    result = _read_jsonl(w.trajectory_path)[0]["code_blocks"][0]["result"]
    assert result["locals"]["ctx"] == "big text"
    assert isinstance(result["locals"]["fn"], str)  # non-primitive -> repr
