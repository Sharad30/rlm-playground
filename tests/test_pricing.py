"""Tests for pricing + usage normalization."""

from __future__ import annotations

import math

import pytest

from rlm_lab.config import REPO_ROOT
from rlm_lab.pricing import ModelPrice, Pricing, Usage


def _pricing() -> Pricing:
    return Pricing(
        {
            "m": ModelPrice(input=3.0, output=15.0, cache_write=3.75, cache_read=0.30),
        }
    )


def test_cost_counts_all_four_usage_components():
    p = _pricing()
    usage = Usage(
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        cache_read_tokens=1_000_000,
        cache_write_tokens=1_000_000,
    )
    # 3 + 15 + 0.30 + 3.75 = 22.05
    assert math.isclose(p.cost_usd("m", usage), 22.05, rel_tol=1e-9)


def test_cost_zero_usage_is_zero():
    assert _pricing().cost_usd("m", Usage()) == 0.0


def test_cache_read_much_cheaper_than_input():
    p = _pricing()
    read = p.cost_usd("m", Usage(cache_read_tokens=1_000_000))
    fresh = p.cost_usd("m", Usage(input_tokens=1_000_000))
    assert read == pytest.approx(0.30)
    assert fresh == pytest.approx(3.00)
    assert read < fresh


def test_unknown_model_raises_helpful_error():
    with pytest.raises(KeyError, match="No pricing for model"):
        _pricing().cost_usd("nope", Usage(input_tokens=1))


def test_usage_from_anthropic_reads_cache_fields_from_object():
    class FakeUsage:
        input_tokens = 10
        output_tokens = 20
        cache_read_input_tokens = 30
        cache_creation_input_tokens = 40

    u = Usage.from_anthropic(FakeUsage())
    assert (u.input_tokens, u.output_tokens, u.cache_read_tokens, u.cache_write_tokens) == (
        10,
        20,
        30,
        40,
    )
    assert u.total_tokens == 100


def test_usage_from_anthropic_handles_dict_and_missing_fields():
    u = Usage.from_anthropic({"input_tokens": 5, "output_tokens": 7})
    assert u.input_tokens == 5
    assert u.output_tokens == 7
    assert u.cache_read_tokens == 0
    assert u.cache_write_tokens == 0


def test_real_pricing_toml_loads_and_has_default_models():
    p = Pricing.from_toml(REPO_ROOT / "pricing.toml")
    # Root + sub defaults must be priced or the whole system can't compute cost.
    assert p.price_for("claude-sonnet-4-6").input == 3.00
    assert p.price_for("claude-haiku-4-5-20251001").input == 1.00
    # Cache write is 1.25x input, cache read 0.1x input (sanity on the table).
    sonnet = p.price_for("claude-sonnet-4-6")
    assert sonnet.cache_write == pytest.approx(sonnet.input * 1.25)
    assert sonnet.cache_read == pytest.approx(sonnet.input * 0.10)
