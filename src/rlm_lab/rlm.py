"""The RLM loop: ``rlm_completion(query, context, cfg) -> RLMResult``.

Ports the iterative structure of rlm-minimal's ``RLM_REPL`` (root writes code ->
we execute -> truncated output rejoins history) but uses our own pieces: the
subprocess sandbox, the ``answer``-dict FINAL mechanism (rlm-official), the Meter
+ QueryLedger for cost/budget, and the visualizer-compatible trajectory writer.

The root never sees the full context — only ``context.metadata()`` and truncated
REPL output ever enter its message history. That invariant is tested.
"""

from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass, field

from .clients.base import LMClient
from .config import Config
from .context import ContextObject, as_context
from .ledger import BUDGET, ERROR, FINAL, MAX_ITERS, LedgerSummary, QueryLedger
from .meter import Meter
from .pricing import Pricing
from .prompts import initial_user_message, no_code_nudge, root_system_prompt
from .sandbox import SubprocessSandbox
from .sandbox.base import ExecResult
from .trajectory import (
    CodeBlock,
    ExecResult as TrajExecResult,
    RLMIteration,
    RLMMetadata,
    RunWriter,
    SubCallLog,
)

_CODE_BLOCK = re.compile(r"```(?:repl|python)\s*\n(.*?)```", re.DOTALL)


def find_code_blocks(text: str) -> list[str]:
    """Extract ```repl``` / ```python``` fenced blocks, in order."""
    return [m.group(1).rstrip("\n") for m in _CODE_BLOCK.finditer(text)]


def truncate_output(text: str, *, max_chars: int, marker: str) -> str:
    """Truncate ``text`` to ``max_chars``, appending a total-length marker.

    This is what keeps a giant stdout from re-entering the root's context.
    """
    if len(text) <= max_chars:
        return text
    note = marker.format(total=len(text))
    return text[:max_chars] + f"\n...{note}"


@dataclass
class RLMResult:
    """Everything an RLM query produced."""

    answer: str
    termination_reason: str  # final | budget | max_iters | error
    ledger: LedgerSummary
    trajectory_path: str | None
    budget_exceeded: bool
    iterations: int
    # The root's full message history — exposed so callers/tests can assert the
    # context-leak invariant. Contains only prompts + code + truncated output.
    root_messages: list[dict] = field(default_factory=list)


def _format_results(blocks: list[tuple[str, str]]) -> str:
    """Render executed code + (already-truncated) output as one user turn."""
    parts = []
    for code, output in blocks:
        parts.append(f"Code executed:\n```python\n{code}\n```\n\nREPL output:\n{output}")
    return "\n\n".join(parts)


def _exec_output_text(res: ExecResult, cfg: Config) -> str:
    """Combine stdout/stderr/timeout into the truncated text the root sees."""
    out = truncate_output(
        res.stdout, max_chars=cfg.truncation.max_stdout_chars, marker=cfg.truncation.marker
    )
    extras = []
    if res.stderr.strip():
        extras.append("[stderr]\n" + res.stderr.strip())
    if res.timed_out:
        extras.append("[cell timed out]")
    if extras:
        out = (out + "\n" + "\n".join(extras)).strip()
    return out or "(no output)"


def rlm_completion(
    query: str,
    context: ContextObject | str,
    cfg: Config,
    *,
    root_client: LMClient,
    sub_client: LMClient,
    write_trajectory: bool = True,
) -> RLMResult:
    """Run the RLM loop for one query against one context object."""
    context = as_context(context)
    query_id = uuid.uuid4().hex[:8]

    pricing = Pricing.from_toml(cfg.pricing_path)
    meter = Meter(pricing)
    ledger = QueryLedger(query_id, cfg.budget)
    meter.add_sink(ledger.add_call)

    writer: RunWriter | None = None
    if write_trajectory:
        writer = RunWriter(cfg.runs_dir)
        meter.add_sink(writer.write_call)
        writer.write_metadata(
            RLMMetadata(
                root_model=root_client.model,
                max_depth=cfg.max_depth,
                max_iterations=cfg.budget.max_iterations,
                backend_kwargs={"root": root_client.model, "sub": sub_client.model},
            )
        )

    # Per-cell buffer of sub-LM calls, so each iteration's trajectory can log its
    # own rlm_calls. Populated by the injected llm_query callback below.
    sub_logs: list[SubCallLog] = []

    def llm_query(prompt: str) -> str:
        # Guard the runaway caps (cost / sub-calls / tokens) but NOT max_iterations
        # — an in-progress cell on the last iteration may still call the sub-LM.
        breach = ledger.check_budget()
        if breach and "max_iterations" not in breach:
            return f"[budget exceeded ({breach}); sub-LM call skipped]"
        resp = sub_client.complete(
            messages=[{"role": "user", "content": prompt}], max_tokens=cfg.max_tokens
        )
        rec = meter.record(
            role="sub",
            model=sub_client.model,
            usage=resp.usage,
            latency_ms=resp.latency_ms,
            request_id=resp.request_id,
        )
        sub_logs.append(
            SubCallLog(
                root_model=sub_client.model,
                prompt=prompt,
                response=resp.text,
                usage_summary={
                    "model_usage_summaries": {
                        sub_client.model: {
                            "total_calls": 1,
                            "total_input_tokens": resp.usage.input_tokens,
                            "total_output_tokens": resp.usage.output_tokens,
                        }
                    }
                },
                execution_time=resp.latency_ms / 1000.0,
                cost_usd=rec.cost_usd,
            )
        )
        return resp.text

    sandbox = SubprocessSandbox(
        llm_query=llm_query,
        cell_timeout_s=cfg.sandbox.cell_timeout_s,
        allowed_modules=cfg.sandbox.allowed_modules,
        context_var=cfg.sandbox.context_var,
        startup_timeout_s=cfg.sandbox.startup_timeout_s,
    )

    system = root_system_prompt()
    messages: list[dict] = [
        {"role": "user", "content": initial_user_message(context.metadata(), query)}
    ]
    answer: str | None = None
    best_effort = ""
    reason = MAX_ITERS

    try:
        sandbox.setup()
        sandbox.load_context(context.payload())

        for _ in range(cfg.budget.max_iterations):
            ledger.bump_iteration()
            t0 = time.perf_counter()
            resp = root_client.complete(
                messages=messages,
                system=system,
                max_tokens=cfg.max_tokens,
                cache_system=cfg.enable_prompt_caching,
            )
            root_rec = meter.record(
                role="root",
                model=root_client.model,
                usage=resp.usage,
                latency_ms=resp.latency_ms,
                request_id=resp.request_id,
            )

            prompt_snapshot = [dict(m) for m in messages]  # what the root saw this turn

            # A refusal is terminal — don't spin the loop 15 times on empty output.
            if resp.stop_reason == "refusal":
                if writer is not None:
                    writer.write_iteration(
                        RLMIteration(
                            prompt=prompt_snapshot,
                            response=resp.text,
                            final_answer=None,
                            iteration_time=time.perf_counter() - t0,
                            cost_usd=root_rec.cost_usd,
                        )
                    )
                answer = (
                    "[the model returned stop_reason=refusal — often a false-positive "
                    "safety classification on benign content; try rephrasing the query "
                    "or context]"
                )
                reason = ERROR
                break
            messages.append({"role": "assistant", "content": resp.text})

            # Execute only the FIRST code block per turn (strict one-cell REPL).
            # The model must see this cell's output before writing the next, which
            # is the whole point of the iterative loop — otherwise it writes many
            # blocks speculatively and finalizes without reacting to their output.
            all_blocks = find_code_blocks(resp.text)
            blocks = all_blocks[:1]
            code_logs: list[CodeBlock] = []
            final_answer: str | None = None
            iter_cost = root_rec.cost_usd
            multi = len(all_blocks) > 1

            if not blocks:
                user_msg = no_code_nudge()
            else:
                rendered: list[tuple[str, str]] = []
                for code in blocks:
                    before = len(sub_logs)
                    res = sandbox.execute_code(code)
                    if res.answer_content:
                        best_effort = res.answer_content
                    output = _exec_output_text(res, cfg)
                    rendered.append((code, output))
                    block_subs = sub_logs[before:]
                    iter_cost += sum(s.cost_usd or 0.0 for s in block_subs)
                    code_logs.append(
                        CodeBlock(
                            code=code,
                            result=TrajExecResult(
                                stdout=res.stdout,
                                stderr=res.stderr,
                                execution_time=res.execution_time,
                                rlm_calls=block_subs,
                                final_answer=res.final_answer,
                                cost_usd=sum(s.cost_usd or 0.0 for s in block_subs) or None,
                            ),
                        )
                    )
                    if res.final_answer is not None:
                        final_answer = res.final_answer
                user_msg = _format_results(rendered)
                if multi:
                    user_msg += (
                        "\n\n[note: only the FIRST code block above was executed. "
                        "Write exactly ONE ```repl``` block per turn and wait for its "
                        "output before writing the next.]"
                    )

            messages.append({"role": "user", "content": user_msg})

            if writer is not None:
                writer.write_iteration(
                    RLMIteration(
                        prompt=prompt_snapshot,
                        response=resp.text,
                        code_blocks=code_logs,
                        final_answer=final_answer,
                        iteration_time=time.perf_counter() - t0,
                        cost_usd=iter_cost,
                    )
                )

            if final_answer is not None:
                answer = final_answer
                reason = FINAL
                break

            breach = ledger.check_budget()
            if breach is not None:
                reason = MAX_ITERS if "max_iterations" in breach else BUDGET
                break
        else:
            reason = MAX_ITERS

        if answer is None:
            answer = best_effort or "(no final answer was produced before the run ended)"
    except Exception as exc:  # noqa: BLE001 — surface as a result, don't crash callers
        reason = ERROR
        answer = f"[error: {type(exc).__name__}: {exc}]"
    finally:
        sandbox.cleanup()

    ledger.finish(reason)
    summary = ledger.summary()
    if writer is not None:
        writer.write_ledger(summary)

    return RLMResult(
        answer=answer,
        termination_reason=reason,
        ledger=summary,
        trajectory_path=str(writer.trajectory_path) if writer else None,
        budget_exceeded=summary.budget_exceeded,
        iterations=summary.iterations,
        root_messages=messages,
    )
