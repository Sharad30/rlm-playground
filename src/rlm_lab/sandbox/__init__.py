"""Sandbox: a swappable REPL environment for the RLM.

The ``Sandbox`` protocol mirrors rlm-official's ``BaseEnv`` interface
(``setup`` / ``load_context`` / ``execute_code`` / ``cleanup``) so their
Docker/IPython environments could be dropped in later. The Phase-1 implementation
is :class:`SubprocessSandbox` — a namespace-isolated Python subprocess with a
hard per-cell timeout and restricted imports.
"""

from .base import ExecResult, Sandbox
from .subprocess_sandbox import SubprocessSandbox

__all__ = ["ExecResult", "Sandbox", "SubprocessSandbox"]
