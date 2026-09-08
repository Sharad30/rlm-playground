"""Tests for the Meter (zero-spend, synthetic usage)."""

from __future__ import annotations

import pytest

from rlm_lab.meter import Meter
from rlm_lab.pricing import ModelPrice, Pricing, Usage


def _meter() -> Meter:
    return Meter(
        Pricing({"m": ModelPrice(input=3.0, output=15.0, cache_write=3.75, cache_read=0.30)})
    )


def test_record_prices_and_populates_fields():
    m = _meter()
    rec = m.record(
        role="root",
        model="m",
        usage=Usage(input_tokens=1000, output_tokens=500),
        latency_ms=123.4,
        request_id="req_1",
    )
    assert rec.role == "root"
    assert rec.model == "m"
    assert rec.input_tokens == 1000
    assert rec.output_tokens == 500
    assert rec.latency_ms == 123.4
    assert rec.request_id == "req_1"
    # 1000*3 + 500*15 = 3000 + 7500 = 10500 micro-dollars -> 0.0105
    assert rec.cost_usd == pytest.approx(0.0105)
    assert rec.total_tokens == 1500
    assert rec.timestamp.endswith("+00:00")  # UTC ISO


def test_sinks_receive_each_record():
    m = _meter()
    seen = []
    m.add_sink(seen.append)
    m.add_sink(seen.append)
    rec = m.record(role="sub", model="m", usage=Usage(input_tokens=1), latency_ms=1.0)
    assert seen == [rec, rec]  # both sinks fired with the same record


def test_record_is_immutable():
    rec = _meter().record(role="root", model="m", usage=Usage(), latency_ms=0.0)
    with pytest.raises(Exception):
        rec.cost_usd = 9.99  # frozen dataclass
