"""Meter: records one CallRecord per API call and computes its USD cost.

The Meter is the single choke point every API call passes through. It knows
nothing about the loop; it just turns (role, model, usage, latency) into a
priced, timestamped, immutable record. This makes it trivial to unit-test with
synthetic usage (zero spend) and impossible for a call to escape metering.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from .pricing import Pricing, Usage

Role = str  # "root" | "sub" | "judge" | "vanilla"  (kept open for Phase 2/3 roles)


@dataclass(frozen=True)
class CallRecord:
    """An immutable record of a single metered API call."""

    timestamp: str  # ISO-8601, UTC
    role: Role
    model: str
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    latency_ms: float
    cost_usd: float
    request_id: str | None = None

    @property
    def total_tokens(self) -> int:
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_read_tokens
            + self.cache_write_tokens
        )

    def to_dict(self) -> dict:
        return asdict(self)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Meter:
    """Prices calls and (optionally) fans each record out to sinks.

    A *sink* is any callable taking a CallRecord — e.g. a QueryLedger's
    ``add_call`` and a RunWriter's ``write_call``. Registering sinks means a
    call is metered, ledgered, and persisted in one place with no chance of an
    unrecorded call.
    """

    def __init__(self, pricing: Pricing) -> None:
        self._pricing = pricing
        self._sinks: list = []

    def add_sink(self, sink) -> None:
        """Register a callable invoked with each new CallRecord."""
        self._sinks.append(sink)

    def record(
        self,
        *,
        role: Role,
        model: str,
        usage: Usage,
        latency_ms: float,
        request_id: str | None = None,
        now: str | None = None,
    ) -> CallRecord:
        """Price a call, build its record, emit it to all sinks, and return it."""
        cost = self._pricing.cost_usd(model, usage)
        record = CallRecord(
            timestamp=now or _utc_now_iso(),
            role=role,
            model=model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_tokens=usage.cache_read_tokens,
            cache_write_tokens=usage.cache_write_tokens,
            latency_ms=latency_ms,
            cost_usd=cost,
            request_id=request_id,
        )
        for sink in self._sinks:
            sink(record)
        return record
