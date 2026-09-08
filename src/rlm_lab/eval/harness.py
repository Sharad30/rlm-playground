"""Eval harness: run each {query, gold} through RLM + vanilla, judge, tabulate.

Each method run is metered by its own QueryLedger (via rlm_completion /
vanilla_completion); the judge call is metered separately and attributed to a
``judge`` cost column. The output is a cost-vs-quality table per method — the
point being to see WHERE the RLM wins or loses, not to cheerlead one case.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..baselines import vanilla_completion
from ..clients.base import LMClient
from ..config import Config
from ..context import TextContext
from ..pricing import Pricing
from ..rlm import rlm_completion
from .dataset import EvalItem
from .judge import JudgeVerdict, judge_answer


@dataclass
class EvalRow:
    query: str
    method: str
    answer: str
    gold: str
    correct: bool
    exact_match: bool
    method_cost_usd: float
    judge_cost_usd: float
    tokens: int
    iterations: int
    sub_calls: int
    latency_s: float
    truncated: bool
    termination: str
    judge_reason: str


@dataclass
class MethodSummary:
    method: str
    n: int
    n_correct: int
    total_method_cost: float
    total_judge_cost: float
    total_tokens: int
    total_latency_s: float
    n_truncated: int

    @property
    def accuracy(self) -> float:
        return self.n_correct / self.n if self.n else 0.0

    @property
    def total_cost(self) -> float:
        return self.total_method_cost + self.total_judge_cost

    @property
    def avg_method_cost(self) -> float:
        return self.total_method_cost / self.n if self.n else 0.0

    @property
    def avg_tokens(self) -> float:
        return self.total_tokens / self.n if self.n else 0.0

    @property
    def avg_latency_s(self) -> float:
        return self.total_latency_s / self.n if self.n else 0.0


@dataclass
class EvalReport:
    rows: list[EvalRow] = field(default_factory=list)
    per_method: dict[str, MethodSummary] = field(default_factory=dict)


def _run_method(method, query, ctx, cfg, root_client, sub_client, write_trajectory):
    """Run one method, returning a uniform tuple regardless of method."""
    if method == "rlm":
        r = rlm_completion(query, ctx, cfg, root_client=root_client,
                           sub_client=sub_client, write_trajectory=write_trajectory)
        s = r.ledger
        return (r.answer, s.total_cost_usd, s.total_tokens, s.iterations,
                s.num_sub_calls, s.wall_time_s, False, r.termination_reason)
    if method == "vanilla":
        r = vanilla_completion(query, ctx, cfg, client=root_client,
                               write_trajectory=write_trajectory)
        s = r.ledger
        return (r.answer, s.total_cost_usd, s.total_tokens, 1, 0,
                s.wall_time_s, r.truncated, r.termination_reason)
    raise ValueError(f"unknown method {method!r}")


def run_eval(
    document: str | TextContext,
    items: list[EvalItem],
    cfg: Config,
    *,
    root_client: LMClient,
    sub_client: LMClient,
    judge_client: LMClient,
    methods: tuple[str, ...] = ("rlm", "vanilla"),
    write_trajectory: bool = False,
) -> EvalReport:
    """Evaluate every (item x method), judging each answer, and aggregate."""
    ctx = document if isinstance(document, TextContext) else TextContext(document)
    pricing = Pricing.from_toml(cfg.pricing_path)
    report = EvalReport()
    summaries = {
        m: MethodSummary(m, 0, 0, 0.0, 0.0, 0, 0.0, 0) for m in methods
    }

    for item in items:
        for method in methods:
            answer, mcost, toks, iters, subs, latency, trunc, term = _run_method(
                method, item.query, ctx, cfg, root_client, sub_client, write_trajectory
            )
            verdict: JudgeVerdict = judge_answer(
                item.query, item.gold_answer, answer, client=judge_client, pricing=pricing
            )
            report.rows.append(
                EvalRow(
                    query=item.query,
                    method=method,
                    answer=answer,
                    gold=item.gold_answer,
                    correct=verdict.correct,
                    exact_match=verdict.exact_match,
                    method_cost_usd=mcost,
                    judge_cost_usd=verdict.cost_usd,
                    tokens=toks,
                    iterations=iters,
                    sub_calls=subs,
                    latency_s=latency,
                    truncated=trunc,
                    termination=term,
                    judge_reason=verdict.reason,
                )
            )
            s = summaries[method]
            s.n += 1
            s.n_correct += int(verdict.correct)
            s.total_method_cost += mcost
            s.total_judge_cost += verdict.cost_usd
            s.total_tokens += toks
            s.total_latency_s += latency
            s.n_truncated += int(trunc)

    report.per_method = summaries
    return report


def render_eval(report: EvalReport) -> str:
    """Render the cost-vs-quality summary table (+ a per-row detail block)."""
    if not report.rows:
        return "No eval rows."

    header = (
        f"{'method':<9} {'acc':>7} {'avg_cost$':>10} {'avg_tok':>9} "
        f"{'avg_s':>6} {'judge$':>8} {'total$':>9} {'trunc':>6}"
    )
    lines = ["=== cost vs quality (per method) ===", header, "-" * len(header)]
    for m, s in report.per_method.items():
        lines.append(
            f"{m:<9} {s.n_correct}/{s.n:<5} {s.avg_method_cost:>10.4f} "
            f"{s.avg_tokens:>9,.0f} {s.avg_latency_s:>6.0f} {s.total_judge_cost:>8.4f} "
            f"{s.total_cost:>9.4f} {s.n_truncated:>6d}"
        )

    lines.append("\n=== per-query detail ===")
    for r in report.rows:
        mark = "✓" if r.correct else "✗"
        note = " [TRUNCATED]" if r.truncated else ""
        lines.append(
            f"{mark} [{r.method:<7}] {r.query[:48]!r} -> {r.answer[:40]!r} "
            f"(${r.method_cost_usd:.4f}, {r.iterations}it/{r.sub_calls}sub){note}"
        )
    return "\n".join(lines)
