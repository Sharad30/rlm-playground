"""Baselines for cost/quality comparison against the RLM.

``vanilla_completion`` is the obvious alternative to an RLM: stuff the whole
document into a single model call and ask the question. It is metered through the
exact same Meter/QueryLedger/RunWriter path as the RLM (role ``"vanilla"``), so the
numbers are directly comparable. If the document exceeds the model's practical
window it is truncated and the result is flagged lossy — which is precisely where
the RLM's chunk-and-delegate approach wins (it never has to drop context).
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass

from .clients.base import LMClient
from .config import Config
from .context import ContextObject, as_context
from .ledger import ERROR, FINAL, LedgerSummary, QueryLedger
from .meter import Meter
from .pricing import Pricing
from .prompts import vanilla_system_prompt, vanilla_user_message
from .trajectory import RLMIteration, RLMMetadata, RunWriter


@dataclass
class BaselineResult:
    """Outcome of a baseline run (shape parallels RLMResult for easy comparison)."""

    answer: str
    termination_reason: str  # final | error
    ledger: LedgerSummary
    trajectory_path: str | None
    truncated: bool  # was the document too large to fit in one call?


def vanilla_completion(
    query: str,
    context: ContextObject | str,
    cfg: Config,
    *,
    client: LMClient,
    write_trajectory: bool = True,
) -> BaselineResult:
    """Answer ``query`` by stuffing the whole document into one metered call."""
    context = as_context(context)
    query_id = uuid.uuid4().hex[:8]

    pricing = Pricing.from_toml(cfg.pricing_path)
    meter = Meter(pricing)
    ledger = QueryLedger(query_id, cfg.budget)
    meter.add_sink(ledger.add_call)

    writer: RunWriter | None = None
    if write_trajectory:
        writer = RunWriter(cfg.runs_dir, name="vanilla")
        meter.add_sink(writer.write_call)
        writer.write_metadata(
            RLMMetadata(
                root_model=client.model,
                max_depth=0,
                max_iterations=1,
                environment_type="none",
                backend_kwargs={"baseline": "vanilla", "model": client.model},
            )
        )

    doc = context.payload()
    truncated = len(doc) > cfg.vanilla_max_chars
    if truncated:
        doc = doc[: cfg.vanilla_max_chars]

    system = vanilla_system_prompt()
    user = vanilla_user_message(doc, query, truncated=truncated)

    answer = ""
    reason = FINAL
    t0 = time.perf_counter()
    try:
        resp = client.complete(messages=[{"role": "user", "content": user}], system=system,
                               max_tokens=cfg.max_tokens)
        meter.record(
            role="vanilla",
            model=client.model,
            usage=resp.usage,
            latency_ms=resp.latency_ms,
            request_id=resp.request_id,
        )
        if resp.stop_reason == "refusal":
            reason = ERROR
            answer = "[the model returned stop_reason=refusal on the stuffed document]"
        else:
            answer = resp.text
    except Exception as exc:  # noqa: BLE001
        reason = ERROR
        answer = f"[error: {type(exc).__name__}: {exc}]"
    ledger.bump_iteration()

    if writer is not None:
        # Log a redacted prompt (don't dump the whole document into the log file).
        redacted = f"[document of {len(doc):,} chars omitted from log]\n\nQUESTION: {query}"
        writer.write_iteration(
            RLMIteration(
                prompt=[{"role": "system", "content": system},
                        {"role": "user", "content": redacted}],
                response=answer,
                final_answer=answer if reason == FINAL else None,
                iteration_time=time.perf_counter() - t0,
                cost_usd=ledger.total_cost_usd,
            )
        )

    ledger.finish(reason)
    summary = ledger.summary()
    if writer is not None:
        writer.write_ledger(summary)

    return BaselineResult(
        answer=answer,
        termination_reason=reason,
        ledger=summary,
        trajectory_path=str(writer.trajectory_path) if writer else None,
        truncated=truncated,
    )
