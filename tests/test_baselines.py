"""Tests for the vanilla baseline (MockLM, zero spend)."""

from __future__ import annotations

import json

from rlm_lab.baselines import vanilla_completion
from rlm_lab.clients import MockLM
from rlm_lab.config import load_config
from rlm_lab.context import TextContext
from rlm_lab.ledger import ERROR, FINAL
from rlm_lab.pricing import Usage

MODEL = "claude-sonnet-4-6"


def _cfg(tmp_path, **over):
    return load_config().with_overrides(runs_dir=tmp_path, **over)


def _client(text="The answer is 42.", **kw):
    return MockLM([text], model=MODEL, usage=Usage(input_tokens=50000, output_tokens=30), **kw)


def test_single_call_stuffs_document_and_answers(tmp_path):
    res = vanilla_completion("What is the answer?", "big document text",
                             _cfg(tmp_path), client=_client())
    assert res.answer == "The answer is 42."
    assert res.termination_reason == FINAL
    assert res.truncated is False
    assert res.ledger.num_calls == 1
    assert res.ledger.total_cost_usd > 0


def test_whole_document_is_sent(tmp_path):
    client = _client()
    doc = "SENTINEL_DOC_CONTENT " * 100
    vanilla_completion("q", doc, _cfg(tmp_path), client=client)
    # Vanilla intentionally stuffs the full document into the one user message.
    sent = client.calls[0]["messages"][0]["content"]
    assert "SENTINEL_DOC_CONTENT" in sent


def test_truncation_flagged_when_doc_too_large(tmp_path):
    client = _client()
    doc = "x" * 1000
    res = vanilla_completion("q", TextContext(doc), _cfg(tmp_path, vanilla_max_chars=100),
                             client=client)
    assert res.truncated is True
    sent = client.calls[0]["messages"][0]["content"]
    assert "TRUNCATED" in sent  # the note is included for the model
    # Only the first 100 chars of the doc were stuffed.
    assert sent.count("x") == 100


def test_refusal_handled(tmp_path):
    client = MockLM([""], model=MODEL, stop_reason="refusal",
                    usage=Usage(input_tokens=100, output_tokens=1))
    res = vanilla_completion("q", "doc", _cfg(tmp_path), client=client)
    assert res.termination_reason == ERROR
    assert "refusal" in res.answer


def test_trajectory_redacts_the_document(tmp_path):
    res = vanilla_completion("q", "SECRET_DOC " * 50, _cfg(tmp_path), client=_client())
    lines = [json.loads(x) for x in open(res.trajectory_path)]
    meta = lines[0]
    assert meta["type"] == "metadata"
    assert meta["environment_type"] == "none"
    it = lines[1]
    logged = str(it["prompt"])
    assert "SECRET_DOC" not in logged  # doc redacted from the log
    assert "omitted from log" in logged


def test_write_trajectory_false(tmp_path):
    res = vanilla_completion("q", "doc", _cfg(tmp_path), client=_client(), write_trajectory=False)
    assert res.trajectory_path is None
