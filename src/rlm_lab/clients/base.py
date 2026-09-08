"""LMClient protocol + response type.

Mirrors the shape of rlm-official's ``BaseLM`` but returns a single value object
(text + normalized Usage + latency + request id) rather than a bare string with a
side-channel usage read — so the Meter gets everything it needs from one return.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence, runtime_checkable

from ..pricing import Usage

# A message is a {"role": ..., "content": ...} dict (Anthropic shape).
Message = dict


@dataclass
class LMResponse:
    """One completion's text plus everything the Meter needs to price it."""

    text: str
    usage: Usage
    latency_ms: float
    model: str
    request_id: str | None = None
    stop_reason: str | None = None  # "end_turn" | "max_tokens" | "refusal" | ...


@runtime_checkable
class LMClient(Protocol):
    """Any chat LM the RLM loop can call for the root or the sub role."""

    model: str

    def complete(
        self,
        *,
        messages: Sequence[Message],
        system: str | None = None,
        max_tokens: int = 8192,
        cache_system: bool = False,
    ) -> LMResponse:
        """Return a completion for ``messages`` (with optional cached system)."""
        ...
