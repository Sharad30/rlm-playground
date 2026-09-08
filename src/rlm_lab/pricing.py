"""Pricing: load per-model $/MTok from pricing.toml and compute USD cost.

Cost is computed from all four Anthropic usage components, not just input/output.
`usage.input_tokens` is the *uncached remainder* — cache read/write tokens are
billed separately (cache read ~0.1x input, 5-minute cache write ~1.25x input).
rlm-official's client silently drops the cache components; we do not.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelPrice:
    """USD per 1,000,000 tokens for one model."""

    input: float
    output: float
    cache_write: float
    cache_read: float


@dataclass(frozen=True)
class Usage:
    """Normalized token usage for a single API call.

    Decoupled from the Anthropic SDK so the Meter can be unit-tested without a
    live response. Use :meth:`from_anthropic` to adapt a real ``response.usage``.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        """Total prompt+completion tokens across all four billed components."""
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_read_tokens
            + self.cache_write_tokens
        )

    @classmethod
    def from_anthropic(cls, usage: object) -> Usage:
        """Adapt an Anthropic ``response.usage`` object (or dict-like)."""

        def get(name: str) -> int:
            if isinstance(usage, dict):
                value = usage.get(name)
            else:
                value = getattr(usage, name, None)
            return int(value or 0)

        return cls(
            input_tokens=get("input_tokens"),
            output_tokens=get("output_tokens"),
            cache_read_tokens=get("cache_read_input_tokens"),
            cache_write_tokens=get("cache_creation_input_tokens"),
        )


class Pricing:
    """Model -> ModelPrice table with a cost function."""

    def __init__(self, prices: dict[str, ModelPrice]) -> None:
        self._prices = prices

    @classmethod
    def from_toml(cls, path: str | Path) -> Pricing:
        """Load a pricing table from a TOML file (see pricing.toml)."""
        with open(path, "rb") as fh:
            data = tomllib.load(fh)
        models = data.get("models", {})
        prices = {
            name: ModelPrice(
                input=float(row["input"]),
                output=float(row["output"]),
                cache_write=float(row["cache_write"]),
                cache_read=float(row["cache_read"]),
            )
            for name, row in models.items()
        }
        return cls(prices)

    def price_for(self, model: str) -> ModelPrice:
        """Return the price row for ``model`` or raise a clear error."""
        try:
            return self._prices[model]
        except KeyError:
            known = ", ".join(sorted(self._prices)) or "(none)"
            raise KeyError(
                f"No pricing for model {model!r}. Add it to pricing.toml. Known: {known}"
            ) from None

    def cost_usd(self, model: str, usage: Usage) -> float:
        """Compute the USD cost of one call from its usage."""
        p = self.price_for(model)
        micro = (
            usage.input_tokens * p.input
            + usage.output_tokens * p.output
            + usage.cache_read_tokens * p.cache_read
            + usage.cache_write_tokens * p.cache_write
        )
        return micro / 1_000_000
