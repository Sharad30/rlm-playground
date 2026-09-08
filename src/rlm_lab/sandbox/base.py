"""Sandbox protocol + execution-result type.

The protocol deliberately mirrors rlm-official's ``BaseEnv`` (three core methods
plus a cleanup convention) so a heavier environment can be swapped in without the
loop changing:

    setup()                 -> boot the environment
    load_context(payload)   -> bind the full input to the REPL's `ctx` variable
    execute_code(code)      -> run one code block, return an ExecResult
    cleanup()               -> tear down (idempotent; also via context manager)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol, runtime_checkable

# The injected sub-LM call function. Phase 1: a single sub-LM completion. The
# type is a plain Callable so a nested RLM could be swapped in for depth > 1
# (rlm-minimal's Sub_RLM -> RLM_REPL swap) with no signature change.
LLMQueryFn = Callable[[str], str]


@dataclass
class ExecResult:
    """Outcome of executing one code block in the sandbox.

    ``final_answer`` is set (to ``str(answer["content"])``) iff the executed code
    set ``answer["ready"] = True`` — the rlm-official FINAL mechanism.
    """

    stdout: str = ""
    stderr: str = ""
    execution_time: float = 0.0
    timed_out: bool = False
    final_answer: str | None = None
    answer_content: str = ""  # current answer["content"] draft (even if not ready)
    error: str | None = None
    num_llm_queries: int = 0


@runtime_checkable
class Sandbox(Protocol):
    """Interface every REPL environment implements (mirrors BaseEnv)."""

    def setup(self) -> None: ...

    def load_context(self, payload: str) -> None: ...

    def execute_code(self, code: str) -> ExecResult: ...

    def cleanup(self) -> None: ...
