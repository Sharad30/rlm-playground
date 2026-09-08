"""MockLM — a deterministic, zero-spend LMClient for testing the loop.

Returns scripted responses in order (a list of strings, or a callable that maps
the latest messages to a response). Reports a fixed synthetic Usage so the Meter
still produces non-trivial cost numbers without any API call. Records every call
for assertions.
"""

from __future__ import annotations

from typing import Callable, Sequence

from ..pricing import Usage
from .base import LMResponse, Message

Responder = Callable[[Sequence[Message], str | None], str]


class MockLM:
    """A scripted stand-in for a real chat LM."""

    def __init__(
        self,
        responses: Sequence[str] | Responder,
        *,
        model: str = "mock-lm",
        usage: Usage | None = None,
        default: str | None = None,
        latency_ms: float = 1.0,
        stop_reason: str = "end_turn",
    ) -> None:
        self.model = model
        self._responder = responses if callable(responses) else None
        self._scripted = list(responses) if not callable(responses) else []
        self._usage = usage or Usage(input_tokens=1000, output_tokens=100)
        self._default = default
        self._latency_ms = latency_ms
        self._stop_reason = stop_reason
        self.calls: list[dict] = []  # {"messages", "system", "cache_system"}

    def complete(
        self,
        *,
        messages: Sequence[Message],
        system: str | None = None,
        max_tokens: int = 8192,
        cache_system: bool = False,
    ) -> LMResponse:
        self.calls.append(
            {"messages": list(messages), "system": system, "cache_system": cache_system}
        )
        if self._responder is not None:
            text = self._responder(messages, system)
        elif self._scripted:
            text = self._scripted.pop(0)
        elif self._default is not None:
            text = self._default
        else:
            raise IndexError(
                f"MockLM({self.model!r}) ran out of scripted responses "
                f"after {len(self.calls)} call(s) and no default was set."
            )
        return LMResponse(
            text=text,
            usage=self._usage,
            latency_ms=self._latency_ms,
            model=self.model,
            request_id=f"mock_{len(self.calls)}",
            stop_reason=self._stop_reason,
        )
