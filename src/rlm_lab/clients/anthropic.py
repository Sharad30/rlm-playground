"""AnthropicClient — a thin wrapper on the official ``anthropic`` SDK.

Implements the same ``LMClient`` protocol as MockLM, so swapping it into the loop
changes nothing else. Two things rlm-official's client lacked, added here:

  * **Prompt caching** — the root system prompt is sent as a cache-controlled
    block (``cache_control: {"type": "ephemeral"}``). (Note: Anthropic silently
    skips caching prefixes below the per-model minimum — ~2048 tok for Sonnet 4.6
    — so a short system prompt just reports ``cache_creation_input_tokens: 0``.)
  * **Full usage** — all four token fields (input/output/cache_read/cache_write)
    flow into the Meter via ``Usage.from_anthropic``.
"""

from __future__ import annotations

import time
from typing import Sequence

from ..pricing import Usage
from .base import LMResponse, Message


class AnthropicClient:
    """A metered-friendly chat client for one Claude model."""

    def __init__(self, model: str, *, max_tokens: int = 8192, timeout: float = 300.0) -> None:
        import anthropic  # imported here so the module imports without a key

        self.model = model
        self._max_tokens = max_tokens
        self._client = anthropic.Anthropic(timeout=timeout)

    def _system_param(self, system: str | None, cache_system: bool):
        if not system:
            return None
        if cache_system:
            return [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
        return system

    def complete(
        self,
        *,
        messages: Sequence[Message],
        system: str | None = None,
        max_tokens: int | None = None,
        cache_system: bool = False,
    ) -> LMResponse:
        kwargs: dict = {
            "model": self.model,
            "max_tokens": max_tokens or self._max_tokens,
            "messages": list(messages),
        }
        sys_param = self._system_param(system, cache_system)
        if sys_param is not None:
            kwargs["system"] = sys_param

        start = time.perf_counter()
        resp = self._client.messages.create(**kwargs)
        latency_ms = (time.perf_counter() - start) * 1000.0

        # Text = concatenation of text blocks (skip any thinking block).
        text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
        return LMResponse(
            text=text,
            usage=Usage.from_anthropic(resp.usage),
            latency_ms=latency_ms,
            model=self.model,
            request_id=getattr(resp, "_request_id", None),
            stop_reason=getattr(resp, "stop_reason", None),
        )

    def count_tokens(
        self, *, messages: Sequence[Message], system: str | None = None, cache_system: bool = False
    ) -> int:
        """Server-side token count (free) for pre-flight cost estimation."""
        kwargs: dict = {"model": self.model, "messages": list(messages)}
        sys_param = self._system_param(system, cache_system)
        if sys_param is not None:
            kwargs["system"] = sys_param
        return self._client.messages.count_tokens(**kwargs).input_tokens
