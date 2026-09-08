"""Tests for MockLM (the zero-spend LMClient stand-in)."""

from __future__ import annotations

import pytest

from rlm_lab.clients import LMClient, MockLM
from rlm_lab.pricing import Usage


def test_conforms_to_lmclient_protocol():
    assert isinstance(MockLM(["a"], model="m"), LMClient)


def test_scripted_responses_in_order():
    lm = MockLM(["one", "two"], model="m")
    assert lm.complete(messages=[{"role": "user", "content": "x"}]).text == "one"
    assert lm.complete(messages=[{"role": "user", "content": "y"}]).text == "two"


def test_records_calls():
    lm = MockLM(["a"], model="m")
    lm.complete(messages=[{"role": "user", "content": "hi"}], system="sys", cache_system=True)
    assert lm.calls[0]["system"] == "sys"
    assert lm.calls[0]["cache_system"] is True


def test_default_used_when_scripts_exhausted():
    lm = MockLM([], model="m", default="fallback")
    assert lm.complete(messages=[]).text == "fallback"
    assert lm.complete(messages=[]).text == "fallback"


def test_raises_when_exhausted_without_default():
    lm = MockLM(["only"], model="m")
    lm.complete(messages=[])
    with pytest.raises(IndexError, match="ran out of scripted responses"):
        lm.complete(messages=[])


def test_callable_responder():
    def responder(messages, system):
        return f"saw {len(messages)} messages"

    lm = MockLM(responder, model="m")
    assert lm.complete(messages=[{}, {}]).text == "saw 2 messages"


def test_usage_and_request_id_populated():
    lm = MockLM(["a"], model="m", usage=Usage(input_tokens=42, output_tokens=7))
    r = lm.complete(messages=[])
    assert r.usage.input_tokens == 42
    assert r.model == "m"
    assert r.request_id == "mock_1"
