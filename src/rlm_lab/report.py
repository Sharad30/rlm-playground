"""Report: aggregate cost/latency across all runs under ``runs/``.

Reads each run's ``ledger.json`` (per-query summary) and ``calls.jsonl`` (raw
latencies) and produces a per-query table plus cumulative spend and latency
p50/p95. Pure functions + a plain-text renderer, so it is easy to unit-test
without touching a terminal.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass
class RunReport:
    """One run's row in the report."""

    run: str  # run directory name
    query_id: str
    total_cost_usd: float
    root_cost_usd: float
    sub_cost_usd: float
    total_tokens: int
    root_tokens: int
    sub_tokens: int
    iterations: int
    num_sub_calls: int
    wall_time_s: float
    budget_exceeded: bool
    termination_reason: str | None
    latency_p50_ms: float
    latency_p95_ms: float


def _percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile (pct in [0, 100]). Empty -> 0.0."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = max(1, min(len(ordered), math.ceil(pct / 100 * len(ordered))))
    return ordered[rank - 1]


def _load_latencies(calls_path: Path) -> list[float]:
    if not calls_path.exists():
        return []
    out: list[float] = []
    for line in calls_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(float(json.loads(line)["latency_ms"]))
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue
    return out


def load_runs(runs_dir: str | Path) -> list[RunReport]:
    """Scan ``runs_dir`` for run subdirectories with a ``ledger.json``."""
    base = Path(runs_dir)
    if not base.exists():
        return []
    reports: list[RunReport] = []
    for run_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        ledger_path = run_dir / "ledger.json"
        if not ledger_path.exists():
            continue
        try:
            s = json.loads(ledger_path.read_text())
        except json.JSONDecodeError:
            continue
        latencies = _load_latencies(run_dir / "calls.jsonl")
        reports.append(
            RunReport(
                run=run_dir.name,
                query_id=s.get("query_id", "?"),
                total_cost_usd=s.get("total_cost_usd", 0.0),
                root_cost_usd=s.get("root_cost_usd", 0.0),
                sub_cost_usd=s.get("sub_cost_usd", 0.0),
                total_tokens=s.get("total_tokens", 0),
                root_tokens=s.get("root_input_tokens", 0) + s.get("root_output_tokens", 0),
                sub_tokens=s.get("sub_input_tokens", 0) + s.get("sub_output_tokens", 0),
                iterations=s.get("iterations", 0),
                num_sub_calls=s.get("num_sub_calls", 0),
                wall_time_s=s.get("wall_time_s", 0.0),
                budget_exceeded=s.get("budget_exceeded", False),
                termination_reason=s.get("termination_reason"),
                latency_p50_ms=_percentile(latencies, 50),
                latency_p95_ms=_percentile(latencies, 95),
            )
        )
    return reports


def render_report(reports: list[RunReport]) -> str:
    """Render a plain-text table + cumulative totals."""
    if not reports:
        return "No runs found. Run `rlm-lab ask ...` first (runs/ is empty)."

    header = (
        f"{'run':<22} {'cost$':>9} {'root$':>8} {'sub$':>8} "
        f"{'tok':>9} {'iters':>5} {'subs':>5} {'p50ms':>7} {'p95ms':>7} {'term':>10}"
    )
    lines = [header, "-" * len(header)]
    for r in reports:
        term = (r.termination_reason or "-")[:10]
        if r.budget_exceeded:
            term = "!" + term[:9]
        lines.append(
            f"{r.run:<22} {r.total_cost_usd:>9.4f} {r.root_cost_usd:>8.4f} "
            f"{r.sub_cost_usd:>8.4f} {r.total_tokens:>9,d} {r.iterations:>5d} "
            f"{r.num_sub_calls:>5d} {r.latency_p50_ms:>7.0f} {r.latency_p95_ms:>7.0f} {term:>10}"
        )

    total_cost = sum(r.total_cost_usd for r in reports)
    total_tokens = sum(r.total_tokens for r in reports)
    all_p50 = _percentile([r.latency_p50_ms for r in reports], 50)
    lines += [
        "-" * len(header),
        f"{len(reports)} run(s) | cumulative spend ${total_cost:.4f} | "
        f"{total_tokens:,d} tokens | median run p50 {all_p50:.0f}ms",
    ]
    return "\n".join(lines)
