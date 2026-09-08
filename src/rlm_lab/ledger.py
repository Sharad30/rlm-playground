"""QueryLedger: per-query accounting + budget enforcement.

Accumulates CallRecords for one RLM query, splits cost/tokens by role (root vs
sub), counts iterations and sub-calls, tracks wall time, and enforces the hard
budget caps. The loop consults :meth:`check_budget` after each call/iteration;
on breach it records the termination reason and stops gracefully.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

from .config import BudgetConfig
from .meter import CallRecord

# Termination reasons returned by RLMResult / check_budget.
FINAL = "final"  # model set answer["ready"] = True
MAX_ITERS = "max_iters"  # ran out of iterations without a final answer
BUDGET = "budget"  # a hard budget cap was breached
ERROR = "error"  # an exception ended the run


@dataclass
class LedgerSummary:
    """A JSON-serializable snapshot of a QueryLedger."""

    query_id: str
    total_cost_usd: float
    root_cost_usd: float
    sub_cost_usd: float
    other_cost_usd: float
    root_input_tokens: int
    root_output_tokens: int
    sub_input_tokens: int
    sub_output_tokens: int
    total_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    num_calls: int
    num_root_calls: int
    num_sub_calls: int
    iterations: int
    wall_time_s: float
    budget_exceeded: bool
    termination_reason: str | None

    def to_dict(self) -> dict:
        return asdict(self)


class QueryLedger:
    """Mutable per-query accumulator. One instance per RLM query."""

    def __init__(self, query_id: str, budget: BudgetConfig) -> None:
        self.query_id = query_id
        self.budget = budget
        self.calls: list[CallRecord] = []
        self.iterations = 0
        self.budget_exceeded = False
        self.termination_reason: str | None = None
        self._start = time.monotonic()
        self._elapsed: float | None = None

    # --- recording ---------------------------------------------------------
    def add_call(self, record: CallRecord) -> None:
        """Meter sink: append a metered call."""
        self.calls.append(record)

    def bump_iteration(self) -> None:
        """Called once per root turn."""
        self.iterations += 1

    def finish(self, reason: str) -> None:
        """Stop the wall clock and record the terminal reason (idempotent)."""
        if self._elapsed is None:
            self._elapsed = time.monotonic() - self._start
        self.termination_reason = reason

    # --- derived counts ----------------------------------------------------
    @property
    def num_sub_calls(self) -> int:
        return sum(1 for c in self.calls if c.role == "sub")

    @property
    def num_root_calls(self) -> int:
        return sum(1 for c in self.calls if c.role == "root")

    @property
    def total_cost_usd(self) -> float:
        return sum(c.cost_usd for c in self.calls)

    @property
    def total_tokens(self) -> int:
        return sum(c.total_tokens for c in self.calls)

    @property
    def wall_time_s(self) -> float:
        return self._elapsed if self._elapsed is not None else time.monotonic() - self._start

    # --- budget ------------------------------------------------------------
    def check_budget(self) -> str | None:
        """Return a termination reason if any hard cap is breached, else None.

        Sets ``budget_exceeded`` as a side effect so the flag survives into the
        summary. Called after each metered call and each iteration bump.
        """
        b = self.budget
        breach: str | None = None
        if self.iterations >= b.max_iterations:
            breach = f"max_iterations ({b.max_iterations})"
        elif self.num_sub_calls >= b.max_sub_calls:
            breach = f"max_sub_calls ({b.max_sub_calls})"
        elif self.total_cost_usd >= b.max_cost_usd:
            breach = f"max_cost_usd (${b.max_cost_usd:.4f})"
        elif b.max_total_tokens is not None and self.total_tokens >= b.max_total_tokens:
            breach = f"max_total_tokens ({b.max_total_tokens})"

        if breach is not None:
            self.budget_exceeded = True
            return breach
        return None

    # --- summary -----------------------------------------------------------
    def summary(self) -> LedgerSummary:
        """Build a serializable summary of everything accumulated so far."""

        def cost(role: str) -> float:
            return sum(c.cost_usd for c in self.calls if c.role == role)

        def toks(role: str, kind: str) -> int:
            return sum(getattr(c, kind) for c in self.calls if c.role == role)

        other = sum(c.cost_usd for c in self.calls if c.role not in ("root", "sub"))
        return LedgerSummary(
            query_id=self.query_id,
            total_cost_usd=self.total_cost_usd,
            root_cost_usd=cost("root"),
            sub_cost_usd=cost("sub"),
            other_cost_usd=other,
            root_input_tokens=toks("root", "input_tokens"),
            root_output_tokens=toks("root", "output_tokens"),
            sub_input_tokens=toks("sub", "input_tokens"),
            sub_output_tokens=toks("sub", "output_tokens"),
            total_tokens=self.total_tokens,
            cache_read_tokens=sum(c.cache_read_tokens for c in self.calls),
            cache_write_tokens=sum(c.cache_write_tokens for c in self.calls),
            num_calls=len(self.calls),
            num_root_calls=self.num_root_calls,
            num_sub_calls=self.num_sub_calls,
            iterations=self.iterations,
            wall_time_s=self.wall_time_s,
            budget_exceeded=self.budget_exceeded,
            termination_reason=self.termination_reason,
        )
