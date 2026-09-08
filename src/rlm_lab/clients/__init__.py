"""LM client abstraction. Phase-1/testing ships MockLM; AnthropicClient (M4)
implements the same LMClient protocol so the loop is provider-agnostic."""

from .base import LMClient, LMResponse
from .mock import MockLM

__all__ = ["LMClient", "LMResponse", "MockLM"]
