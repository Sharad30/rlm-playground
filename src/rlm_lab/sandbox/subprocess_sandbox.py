"""SubprocessSandbox — the Phase-1 REPL environment.

Runs code in a namespace-isolated Python subprocess (the worker), enforcing a
hard per-cell timeout (SIGALRM inside the worker) and restricted imports. When
REPL code calls ``llm_query(prompt)``, the worker RPCs back to this parent, which
invokes the injected callback (where the metered sub-LM lives) and returns the
string — so the sub-LM stays in the parent with the Meter, never in the sandbox.
"""

from __future__ import annotations

import contextlib
import os
import socket
import subprocess
import sys

from .base import ExecResult, LLMQueryFn


def _default_llm_query(prompt: str) -> str:  # pragma: no cover - safety default
    return "llm_query is not wired up (no sub-LM callback was provided)."


class SandboxError(RuntimeError):
    """Raised when the worker process is unavailable or misbehaves."""


class SubprocessSandbox:
    """A ``Sandbox`` backed by a persistent worker subprocess."""

    def __init__(
        self,
        *,
        llm_query: LLMQueryFn | None = None,
        cell_timeout_s: float = 30.0,
        allowed_modules: tuple[str, ...] = (),
        context_var: str = "ctx",
        startup_timeout_s: float = 15.0,
    ) -> None:
        self._llm_query = llm_query or _default_llm_query
        self._cell_timeout_s = cell_timeout_s
        self._allowed_modules = list(allowed_modules)
        self._context_var = context_var
        self._startup_timeout_s = startup_timeout_s
        self._proc: subprocess.Popen | None = None
        self._sock: socket.socket | None = None

    # --- lifecycle ---------------------------------------------------------
    def setup(self) -> None:
        """Spawn the worker and complete the init handshake."""
        parent_sock, child_sock = socket.socketpair()
        env = dict(os.environ)
        env["RLM_SANDBOX_FD"] = str(child_sock.fileno())
        try:
            self._proc = subprocess.Popen(
                [sys.executable, "-m", "rlm_lab.sandbox._worker"],
                env=env,
                pass_fds=(child_sock.fileno(),),
            )
        finally:
            child_sock.close()  # parent keeps only its end

        self._sock = parent_sock
        parent_sock.settimeout(self._startup_timeout_s)
        self._send(
            {
                "op": "init",
                "allowed_modules": self._allowed_modules,
                "context_var": self._context_var,
            }
        )
        reply = self._recv()
        if not reply or reply.get("op") != "ready":
            raise SandboxError(f"worker failed to initialize: {reply!r}")
        parent_sock.settimeout(None)  # blocking for the rest of the session

    def load_context(self, payload: str) -> None:
        """Bind the full input to the worker's ``ctx`` variable."""
        self._require_live()
        self._send({"op": "load_context", "payload": payload})
        reply = self._recv()
        if not reply or reply.get("op") != "ok":
            raise SandboxError(f"load_context failed: {reply!r}")

    def execute_code(self, code: str) -> ExecResult:
        """Run one code block, servicing any ``llm_query`` callbacks it makes."""
        self._require_live()
        self._send({"op": "exec", "code": code, "timeout": self._cell_timeout_s})
        while True:
            msg = self._recv()
            if msg is None:
                raise SandboxError("worker died during execute_code")
            op = msg.get("op")
            if op == "llm_query":
                result = self._call_llm_query(msg.get("prompt", ""))
                self._send({"op": "llm_query_result", "result": result})
            elif op == "exec_result":
                return ExecResult(
                    stdout=msg.get("stdout", ""),
                    stderr=msg.get("stderr", ""),
                    execution_time=msg.get("execution_time", 0.0),
                    timed_out=msg.get("timed_out", False),
                    final_answer=msg.get("final_answer"),
                    answer_content=msg.get("answer_content", ""),
                    error=msg.get("error"),
                    num_llm_queries=msg.get("num_llm_queries", 0),
                )
            else:
                raise SandboxError(f"unexpected message from worker: {msg!r}")

    def cleanup(self) -> None:
        """Shut the worker down; idempotent."""
        if self._sock is not None:
            with contextlib.suppress(OSError):
                self._send({"op": "shutdown"})
            with contextlib.suppress(OSError):
                self._sock.close()
            self._sock = None
        proc = self._proc
        if proc is not None:
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.terminate()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=2)
                if proc.poll() is None:
                    proc.kill()
            self._proc = None

    # --- context manager ---------------------------------------------------
    def __enter__(self) -> SubprocessSandbox:
        self.setup()
        return self

    def __exit__(self, *exc) -> None:
        self.cleanup()

    def __del__(self) -> None:  # best-effort safety net
        with contextlib.suppress(Exception):
            self.cleanup()

    # --- internals ---------------------------------------------------------
    def _call_llm_query(self, prompt: str) -> str:
        """Invoke the injected callback; surface errors into the REPL as text
        (matching rlm-minimal, which returns an error string rather than raising).
        """
        try:
            return str(self._llm_query(prompt))
        except Exception as exc:  # noqa: BLE001
            return f"Error making llm_query: {type(exc).__name__}: {exc}"

    def _require_live(self) -> None:
        if self._sock is None or self._proc is None or self._proc.poll() is not None:
            raise SandboxError("sandbox is not running; call setup() first")

    def _send(self, obj: dict) -> None:
        from .protocol import send_msg

        assert self._sock is not None
        send_msg(self._sock, obj)

    def _recv(self) -> dict | None:
        from .protocol import recv_msg

        assert self._sock is not None
        return recv_msg(self._sock)
