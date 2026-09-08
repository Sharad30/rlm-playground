"""Tests for QueryLedger accounting and budget guards."""

from __future__ import annotations

import pytest

from rlm_lab.config import BudgetConfig
from rlm_lab.ledger import QueryLedger
from rlm_lab.meter import Meter
from rlm_lab.pricing import ModelPrice, Pricing, Usage


def _meter_and_ledger(budget: BudgetConfig | None = None):
    pricing = Pricing(
        {
            "root": ModelPrice(input=3.0, output=15.0, cache_write=3.75, cache_read=0.30),
            "sub": ModelPrice(input=1.0, output=5.0, cache_write=1.25, cache_read=0.10),
        }
    )
    meter = Meter(pricing)
    ledger = QueryLedger("q1", budget or BudgetConfig())
    meter.add_sink(ledger.add_call)
    return meter, ledger


def _root(meter, **usage):
    meter.record(role="root", model="root", usage=Usage(**usage), latency_ms=1.0)


def _sub(meter, **usage):
    meter.record(role="sub", model="sub", usage=Usage(**usage), latency_ms=1.0)


def test_role_split_in_summary():
    meter, ledger = _meter_and_ledger()
    _root(meter, input_tokens=1000, output_tokens=500)  # 0.0105
    _sub(meter, input_tokens=2000, output_tokens=1000)  # 2000*1 + 1000*5 = 7000 -> 0.007
    ledger.bump_iteration()
    s = ledger.summary()
    assert s.num_calls == 2
    assert s.num_root_calls == 1
    assert s.num_sub_calls == 1
    assert s.root_cost_usd == pytest.approx(0.0105)
    assert s.sub_cost_usd == pytest.approx(0.007)
    assert s.total_cost_usd == pytest.approx(0.0175)
    assert s.root_input_tokens == 1000
    assert s.sub_output_tokens == 1000
    assert s.iterations == 1


def test_budget_ok_when_under_caps():
    meter, ledger = _meter_and_ledger(BudgetConfig(max_cost_usd=1.0, max_sub_calls=5))
    _sub(meter, input_tokens=10)
    assert ledger.check_budget() is None
    assert ledger.budget_exceeded is False


def test_budget_cost_cap_breached():
    meter, ledger = _meter_and_ledger(BudgetConfig(max_cost_usd=0.005))
    _root(meter, input_tokens=1000, output_tokens=500)  # 0.0105 > 0.005
    reason = ledger.check_budget()
    assert reason is not None and "max_cost_usd" in reason
    assert ledger.budget_exceeded is True


def test_budget_sub_calls_cap_breached():
    meter, ledger = _meter_and_ledger(BudgetConfig(max_sub_calls=2, max_cost_usd=999))
    _sub(meter, input_tokens=1)
    _sub(meter, input_tokens=1)
    reason = ledger.check_budget()
    assert reason is not None and "max_sub_calls" in reason


def test_budget_iteration_cap_breached():
    _, ledger = _meter_and_ledger(BudgetConfig(max_iterations=3, max_cost_usd=999))
    for _ in range(3):
        ledger.bump_iteration()
    reason = ledger.check_budget()
    assert reason is not None and "max_iterations" in reason


def test_budget_token_cap_breached():
    meter, ledger = _meter_and_ledger(
        BudgetConfig(max_total_tokens=100, max_cost_usd=999, max_sub_calls=999)
    )
    _sub(meter, input_tokens=200)
    reason = ledger.check_budget()
    assert reason is not None and "max_total_tokens" in reason


def test_finish_sets_reason_and_freezes_wall_time():
    _, ledger = _meter_and_ledger()
    ledger.finish("final")
    t1 = ledger.wall_time_s
    t2 = ledger.wall_time_s
    assert ledger.termination_reason == "final"
    assert t1 == t2  # frozen after finish()


def test_summary_is_json_serializable():
    import json

    meter, ledger = _meter_and_ledger()
    _root(meter, input_tokens=1)
    ledger.finish("final")
    json.dumps(ledger.summary().to_dict())  # must not raise
