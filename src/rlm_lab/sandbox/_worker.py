"""Sandbox worker — runs inside the isolated subprocess.

Boots a persistent REPL namespace holding ``ctx`` (the full input), an ``answer``
dict sentinel (the FINAL mechanism), and an injected ``llm_query`` that bridges
back to the parent over a socket. Enforces a hard per-cell timeout with SIGALRM
and blocks imports outside a curated allowlist.

Launched by the parent as ``python -m rlm_lab.sandbox._worker``; the socket fd is
passed in the ``RLM_SANDBOX_FD`` environment variable.
"""

from __future__ import annotations

import builtins as _builtins
import contextlib
import io
import os
import signal
import socket
import time
import traceback

from .protocol import recv_msg, send_msg

_HAS_ITIMER = hasattr(signal, "setitimer")

# Builtins removed from the sandbox namespace (escape hatches / eval family).
_BLOCKED_BUILTINS = frozenset(
    {"eval", "exec", "compile", "open", "input", "breakpoint", "__import__"}
)


class _CellTimeout(Exception):
    """Raised by the SIGALRM handler when a cell exceeds its time budget."""


def _make_restricted_builtins(allowed_modules: set[str]) -> dict:
    """Return a builtins dict with escape hatches removed and imports guarded."""
    safe = {
        name: getattr(_builtins, name)
        for name in dir(_builtins)
        if name not in _BLOCKED_BUILTINS
    }
    real_import = _builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        root = name.split(".")[0] if name else name
        if root not in allowed_modules:
            raise ImportError(
                f"import of {root!r} is blocked in the RLM sandbox "
                f"(allowed: {', '.join(sorted(allowed_modules))})"
            )
        return real_import(name, globals, locals, fromlist, level)

    safe["__import__"] = guarded_import
    return safe


class _Worker:
    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        self.ns: dict = {}
        self.context_var = "ctx"
        self.llm_query_count = 0

    # --- initialization ----------------------------------------------------
    def init(self, allowed_modules: list[str], context_var: str) -> None:
        self.context_var = context_var
        allowed = set(allowed_modules)
        # Pre-import allowed modules so a user `import re` hits the cache and its
        # own (possibly blocked) sub-imports don't trip the guard.
        for mod in allowed:
            with contextlib.suppress(ImportError):
                __import__(mod)
        self.ns = {
            "__name__": "__rlm_sandbox__",
            "__builtins__": _make_restricted_builtins(allowed),
            context_var: None,
            "answer": {"content": "", "ready": False},
            "llm_query": self._llm_query,
        }

    # --- the bridged sub-LM call ------------------------------------------
    def _llm_query(self, prompt: str) -> str:
        """Ask the parent to run the sub-LM; pause the cell timer meanwhile so
        sub-LM latency doesn't count against the cell budget (and there is no
        mid-round-trip desync of the socket)."""
        self.llm_query_count += 1
        remaining = 0.0
        if _HAS_ITIMER:
            remaining = signal.setitimer(signal.ITIMER_REAL, 0)[0]  # pause + read
        try:
            send_msg(self.sock, {"op": "llm_query", "prompt": str(prompt)})
            reply = recv_msg(self.sock)
            if reply is None:
                raise RuntimeError("parent closed during llm_query")
            return str(reply.get("result", ""))
        finally:
            if _HAS_ITIMER and remaining > 0:
                signal.setitimer(signal.ITIMER_REAL, remaining)

    # --- code execution ----------------------------------------------------
    def execute(self, code: str, timeout: float) -> dict:
        # Keep the answer sentinel intact even if the model rebinds it.
        if not isinstance(self.ns.get("answer"), dict):
            self.ns["answer"] = {"content": "", "ready": False}
        self.ns["llm_query"] = self._llm_query

        before = self.llm_query_count
        out, err = io.StringIO(), io.StringIO()
        timed_out = False
        error: str | None = None

        if _HAS_ITIMER and timeout > 0:
            signal.signal(signal.SIGALRM, self._on_alarm)
            signal.setitimer(signal.ITIMER_REAL, timeout)

        start = time.perf_counter()
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                exec(compile(code, "<rlm-cell>", "exec"), self.ns, self.ns)
        except _CellTimeout:
            timed_out = True
            err.write(f"\nCellTimeout: exceeded {timeout}s and was interrupted")
        except BaseException as exc:  # noqa: BLE001 — report, never crash the worker
            error = f"{type(exc).__name__}: {exc}"
            err.write("\n" + "".join(traceback.format_exception_only(type(exc), exc)))
        finally:
            if _HAS_ITIMER and timeout > 0:
                signal.setitimer(signal.ITIMER_REAL, 0)
        elapsed = time.perf_counter() - start

        final_answer = None
        answer_content = ""
        answer = self.ns.get("answer")
        if isinstance(answer, dict):
            answer_content = str(answer.get("content", ""))
            if answer.get("ready"):
                final_answer = answer_content

        return {
            "op": "exec_result",
            "stdout": out.getvalue(),
            "stderr": err.getvalue(),
            "execution_time": elapsed,
            "timed_out": timed_out,
            "final_answer": final_answer,
            "answer_content": answer_content,
            "error": error,
            "num_llm_queries": self.llm_query_count - before,
        }

    @staticmethod
    def _on_alarm(signum, frame) -> None:  # noqa: ARG004
        raise _CellTimeout()

    # --- command loop ------------------------------------------------------
    def serve(self) -> None:
        while True:
            msg = recv_msg(self.sock)
            if msg is None or msg.get("op") == "shutdown":
                return
            op = msg.get("op")
            if op == "init":
                self.init(msg.get("allowed_modules", []), msg.get("context_var", "ctx"))
                send_msg(self.sock, {"op": "ready"})
            elif op == "load_context":
                self.ns[self.context_var] = msg.get("payload")
                send_msg(self.sock, {"op": "ok"})
            elif op == "exec":
                send_msg(self.sock, self.execute(msg["code"], float(msg.get("timeout", 0))))
            else:
                send_msg(self.sock, {"op": "error", "message": f"unknown op {op!r}"})


def main() -> None:
    fd = int(os.environ["RLM_SANDBOX_FD"])
    sock = socket.socket(fileno=fd)
    try:
        _Worker(sock).serve()
    finally:
        with contextlib.suppress(OSError):
            sock.close()


if __name__ == "__main__":
    main()
