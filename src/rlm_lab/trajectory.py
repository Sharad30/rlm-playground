"""Trajectory logging in rlm-official's visualizer-compatible JSONL schema.

We emit ONE `.jsonl` file per run under ``runs/<timestamp>/`` containing:
  * one ``{"type": "metadata", ...}`` header line, then
  * one ``{"type": "iteration", ...}`` line per root turn.

The rlm-official ``visualizer/`` parser (``parse-logs.ts``) tolerates unknown
fields and treats any non-metadata line as an iteration, so our cost fields ride
along as extra keys (e.g. ``iteration.cost_usd``, ``result.cost_usd``) and the UI
ignores them. Alongside the trajectory we write two sidecars the visualizer never
reads: ``calls.jsonl`` (raw metered CallRecords) and ``ledger.json`` (the query
summary) — the source of truth for our own `report` CLI.

Field names in ``to_dict()`` match rlm-official EXACTLY (note ``rlm_calls``, not
``llm_calls``) so the schema stays compatible.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .ledger import LedgerSummary
from .meter import CallRecord

# --- serialization helper --------------------------------------------------


def _serialize_value(value: object) -> object:
    """JSON-safe rendering of a REPL local, matching rlm-official's behavior:
    primitives pass through; everything else becomes a short repr string.
    """
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_serialize_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _serialize_value(v) for k, v in value.items()}
    return repr(value)


# --- schema dataclasses (mirror rlm-official rlm/core/types.py) -------------


@dataclass
class SubCallLog:
    """One sub-LM (``llm_query``) call made from inside a code block."""

    root_model: str
    prompt: str
    response: str
    usage_summary: dict
    execution_time: float
    cost_usd: float | None = None  # our extra field

    def to_dict(self) -> dict:
        d = {
            "root_model": self.root_model,
            "prompt": self.prompt,
            "response": self.response,
            "usage_summary": self.usage_summary,
            "execution_time": self.execution_time,
        }
        if self.cost_usd is not None:
            d["cost_usd"] = self.cost_usd
        return d


@dataclass
class ExecResult:
    """Result of executing one code block in the REPL."""

    stdout: str = ""
    stderr: str = ""
    locals: dict = field(default_factory=dict)
    execution_time: float = 0.0
    rlm_calls: list[SubCallLog] = field(default_factory=list)
    final_answer: str | None = None
    cost_usd: float | None = None  # our extra field (sum of this block's sub-calls)

    def to_dict(self) -> dict:
        d = {
            "stdout": self.stdout,
            "stderr": self.stderr,
            "locals": {k: _serialize_value(v) for k, v in self.locals.items()},
            "execution_time": self.execution_time,
            "rlm_calls": [c.to_dict() for c in self.rlm_calls],
            "final_answer": self.final_answer,
        }
        if self.cost_usd is not None:
            d["cost_usd"] = self.cost_usd
        return d


@dataclass
class CodeBlock:
    code: str
    result: ExecResult

    def to_dict(self) -> dict:
        return {"code": self.code, "result": self.result.to_dict()}


@dataclass
class RLMIteration:
    """One root turn: the prompt sent, the response, and any executed blocks."""

    prompt: list[dict]  # [{"role": ..., "content": ...}, ...]
    response: str
    code_blocks: list[CodeBlock] = field(default_factory=list)
    final_answer: str | None = None
    iteration_time: float | None = None
    cost_usd: float | None = None  # our extra field (this turn's root + sub cost)

    def to_dict(self, *, iteration: int, timestamp: str) -> dict:
        d = {
            "type": "iteration",
            "iteration": iteration,
            "timestamp": timestamp,
            "prompt": self.prompt,
            "response": self.response,
            "code_blocks": [b.to_dict() for b in self.code_blocks],
            "final_answer": self.final_answer,
            "iteration_time": self.iteration_time,
        }
        if self.cost_usd is not None:
            d["cost_usd"] = self.cost_usd
        return d


@dataclass
class RLMMetadata:
    """Run header. Field names/order match rlm-official RLMMetadata.to_dict()."""

    root_model: str
    max_depth: int
    max_iterations: int
    backend: str = "anthropic"
    backend_kwargs: dict = field(default_factory=dict)
    environment_type: str = "subprocess"
    environment_kwargs: dict = field(default_factory=dict)
    other_backends: object | None = None

    def to_dict(self, *, timestamp: str) -> dict:
        return {
            "type": "metadata",
            "timestamp": timestamp,
            "root_model": self.root_model,
            "max_depth": self.max_depth,
            "max_iterations": self.max_iterations,
            "backend": self.backend,
            "backend_kwargs": self.backend_kwargs,
            "environment_type": self.environment_type,
            "environment_kwargs": self.environment_kwargs,
            "other_backends": self.other_backends,
        }


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class RunWriter:
    """Creates a run directory and streams JSONL trajectory + cost sidecars.

    Layout::

        runs/<YYYY-MM-DD_HH-MM-SS>/
            rlm_<timestamp>_<uuid8>.jsonl   # visualizer-compatible trajectory
            calls.jsonl                     # raw metered CallRecords (sidecar)
            ledger.json                     # LedgerSummary (sidecar)
    """

    def __init__(self, base_dir: str | Path, *, name: str = "rlm", stamp: str | None = None) -> None:
        stamp = stamp or datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
        run_id = uuid.uuid4().hex[:8]
        self.dir = Path(base_dir) / stamp
        self.dir.mkdir(parents=True, exist_ok=True)
        self.trajectory_path = self.dir / f"{name}_{stamp}_{run_id}.jsonl"
        self.calls_path = self.dir / "calls.jsonl"
        self.ledger_path = self.dir / "ledger.json"
        self._iteration = 0

    def write_metadata(self, meta: RLMMetadata) -> None:
        self._append(self.trajectory_path, meta.to_dict(timestamp=_utc_now_iso()))

    def write_iteration(self, iteration: RLMIteration) -> None:
        """Append one iteration line; iteration numbers are 1-based, in order."""
        self._iteration += 1
        line = iteration.to_dict(iteration=self._iteration, timestamp=_utc_now_iso())
        self._append(self.trajectory_path, line)

    def write_call(self, record: CallRecord) -> None:
        """Meter sink: append a raw CallRecord to the cost sidecar."""
        self._append(self.calls_path, record.to_dict())

    def write_ledger(self, summary: LedgerSummary) -> None:
        self.ledger_path.write_text(json.dumps(summary.to_dict(), indent=2))

    @staticmethod
    def _append(path: Path, obj: dict) -> None:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(obj) + "\n")
