"""Tests for the subprocess sandbox (real subprocess, no API spend)."""

from __future__ import annotations

import socket

import pytest

from rlm_lab.config import DEFAULT_ALLOWED_MODULES
from rlm_lab.sandbox import ExecResult, Sandbox, SubprocessSandbox
from rlm_lab.sandbox.protocol import recv_msg, send_msg


@pytest.fixture
def sandbox():
    """A live sandbox with an echoing llm_query and a short cell timeout."""
    calls: list[str] = []

    def echo(prompt: str) -> str:
        calls.append(prompt)
        return f"ECHO:{prompt}"

    sb = SubprocessSandbox(
        llm_query=echo,
        cell_timeout_s=1.0,
        allowed_modules=DEFAULT_ALLOWED_MODULES,
        context_var="ctx",
    )
    sb.setup()
    sb._calls = calls  # expose for assertions
    try:
        yield sb
    finally:
        sb.cleanup()


# --- protocol --------------------------------------------------------------


def test_protocol_round_trip():
    a, b = socket.socketpair()
    try:
        send_msg(a, {"op": "hello", "n": 42})
        assert recv_msg(b) == {"op": "hello", "n": 42}
    finally:
        a.close()
        b.close()


def test_recv_returns_none_on_eof():
    a, b = socket.socketpair()
    a.close()
    try:
        assert recv_msg(b) is None
    finally:
        b.close()


# --- core behaviors --------------------------------------------------------


def test_conforms_to_sandbox_protocol(sandbox):
    assert isinstance(sandbox, Sandbox)


def test_persistent_namespace(sandbox):
    assert sandbox.execute_code("x = 21 * 2").error is None
    r = sandbox.execute_code("print(x)")
    assert r.stdout.strip() == "42"


def test_context_loaded_and_visible(sandbox):
    sandbox.load_context("hello world")
    r = sandbox.execute_code("print(len(ctx)); print(ctx[:5])")
    assert r.stdout.splitlines() == ["11", "hello"]


def test_stdout_and_execution_time(sandbox):
    r = sandbox.execute_code("print('hi')")
    assert r.stdout == "hi\n"
    assert r.execution_time >= 0.0
    assert r.error is None


def test_allowed_import_works(sandbox):
    r = sandbox.execute_code("import re; print(bool(re.match('a', 'abc')))")
    assert r.stdout.strip() == "True"
    assert r.error is None


def test_blocked_import_is_reported_not_fatal(sandbox):
    r = sandbox.execute_code("import os")
    assert r.error is not None
    assert "blocked in the RLM sandbox" in r.stderr
    # Sandbox remains usable after a blocked import.
    assert sandbox.execute_code("print(1 + 1)").stdout.strip() == "2"


def test_blocked_builtins_removed(sandbox):
    # open/eval/exec were stripped from builtins -> NameError, not an escape.
    assert sandbox.execute_code("open('x')").error.startswith("NameError")
    assert sandbox.execute_code("eval('1+1')").error.startswith("NameError")


def test_llm_query_bridges_to_parent(sandbox):
    r = sandbox.execute_code("print(llm_query('summarize chunk 1'))")
    assert r.stdout.strip() == "ECHO:summarize chunk 1"
    assert r.num_llm_queries == 1
    assert sandbox._calls == ["summarize chunk 1"]


def test_llm_query_error_returned_as_text():
    def boom(_prompt: str) -> str:
        raise ValueError("sub-LM exploded")

    with SubprocessSandbox(llm_query=boom, cell_timeout_s=1.0) as sb:
        r = sb.execute_code("print(llm_query('x'))")
        assert "Error making llm_query" in r.stdout
        assert "sub-LM exploded" in r.stdout


def test_answer_sentinel_sets_final_answer(sandbox):
    r = sandbox.execute_code('answer["content"] = "8675309"\nanswer["ready"] = True')
    assert r.final_answer == "8675309"


def test_answer_not_ready_yields_no_final(sandbox):
    r = sandbox.execute_code('answer["content"] = "draft"')
    assert r.final_answer is None
    # content persists across cells; only ready flips termination.
    r2 = sandbox.execute_code('print(answer["content"])')
    assert r2.stdout.strip() == "draft"


def test_hard_timeout_interrupts_and_recovers(sandbox):
    r = sandbox.execute_code("while True:\n    pass")
    assert r.timed_out is True
    assert "CellTimeout" in r.stderr
    # The worker survived the timeout and still executes.
    assert sandbox.execute_code("print('alive')").stdout.strip() == "alive"


def test_exception_reports_error_and_preserves_namespace(sandbox):
    sandbox.execute_code("y = 7")
    r = sandbox.execute_code("raise RuntimeError('boom')")
    assert r.error == "RuntimeError: boom"
    assert "RuntimeError: boom" in r.stderr
    assert sandbox.execute_code("print(y)").stdout.strip() == "7"


def test_cleanup_is_idempotent(sandbox):
    sandbox.cleanup()
    sandbox.cleanup()  # must not raise


def test_execute_after_cleanup_raises():
    sb = SubprocessSandbox(cell_timeout_s=1.0)
    sb.setup()
    sb.cleanup()
    from rlm_lab.sandbox.subprocess_sandbox import SandboxError

    with pytest.raises(SandboxError):
        sb.execute_code("print(1)")


def test_exec_result_dataclass_defaults():
    r = ExecResult()
    assert r.stdout == "" and r.final_answer is None and r.num_llm_queries == 0
