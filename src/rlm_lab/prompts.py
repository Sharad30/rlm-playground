"""Prompt loading + message construction for the RLM loop.

The root system prompt lives in ``prompts/root_system.txt`` (plain text, easy to
edit and iterate on). This module loads it and builds the per-turn messages.
"""

from __future__ import annotations

from functools import lru_cache

from .config import REPO_ROOT

PROMPTS_DIR = REPO_ROOT / "prompts"


@lru_cache(maxsize=None)
def root_system_prompt() -> str:
    """The root model's system prompt (cached after first read)."""
    return (PROMPTS_DIR / "root_system.txt").read_text(encoding="utf-8")


def initial_user_message(context_metadata: str, query: str) -> str:
    """The first user turn: the bounded context metadata + the query.

    This is the ONLY place the payload is described to the root, and it contains
    only the metadata preview — never the full ``ctx``.
    """
    # The `original query: "..."` phrasing lets rlm-official's visualizer extract
    # the question for its header (its parser greps for exactly that pattern).
    return (
        "Here is the metadata for the context you will analyze (the full text is "
        "in the REPL variable `ctx`):\n\n"
        f"{context_metadata}\n\n"
        "----------------------------------------\n"
        f'The original query: "{query}"\n\n'
        "Begin by inspecting `ctx` in a ```repl``` block."
    )


def vanilla_system_prompt() -> str:
    """System prompt for the vanilla (single stuffed call) baseline."""
    return (
        "You answer a question using only the document provided in the user message. "
        "If the answer is present, state it directly and concisely. If it is not in "
        "the document, say so."
    )


def vanilla_user_message(document: str, query: str, *, truncated: bool) -> str:
    """The single stuffed user turn: the whole document + the query."""
    note = (
        "\n\n[note: the document was TRUNCATED to fit a single call; the answer may "
        "be missing content that a full read would have found]"
        if truncated
        else ""
    )
    return f"DOCUMENT:\n{document}{note}\n\n----------\nQUESTION: {query}"


def no_code_nudge() -> str:
    """Sent when a turn contained no executable ```repl``` block."""
    return (
        "Your last response contained no ```repl``` code block, so nothing ran. "
        "Write a ```repl``` block to inspect `ctx` / call `llm_query(...)`, or set "
        'answer["ready"] = True if you are done.'
    )
