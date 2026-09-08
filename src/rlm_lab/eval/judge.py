"""LLM-as-judge scoring — metered like any other model call.

Grades whether a candidate answer correctly answers the question given the gold
answer, tolerating paraphrase/format differences (e.g. "The magic number is
7463343" vs gold "7463343"). Uses a plain text verdict (first line CORRECT /
INCORRECT) rather than structured outputs, since not every model tier supports
`output_config.format`.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..clients.base import LMClient
from ..pricing import Pricing

_JUDGE_SYSTEM = (
    "You are a strict grader. You are given a QUESTION, the GOLD (correct) answer, "
    "and a CANDIDATE answer. Decide whether the CANDIDATE correctly answers the "
    "QUESTION, judged against the GOLD answer. Ignore differences in wording, "
    "formatting, or extra explanation — what matters is whether the candidate "
    "conveys the correct answer. Reply with EXACTLY 'CORRECT' or 'INCORRECT' on the "
    "first line, then a one-sentence reason on the second line."
)


@dataclass
class JudgeVerdict:
    correct: bool
    reason: str
    cost_usd: float
    tokens: int
    exact_match: bool  # cheap reference signal: gold string appears in candidate


def judge_answer(
    query: str,
    gold_answer: str,
    candidate: str,
    *,
    client: LMClient,
    pricing: Pricing,
    max_tokens: int = 200,
) -> JudgeVerdict:
    """Grade one candidate answer; returns the verdict plus its own metered cost."""
    user = (
        f"QUESTION:\n{query}\n\nGOLD ANSWER:\n{gold_answer}\n\n"
        f"CANDIDATE ANSWER:\n{candidate}\n\nGrade the candidate."
    )
    resp = client.complete(
        messages=[{"role": "user", "content": user}],
        system=_JUDGE_SYSTEM,
        max_tokens=max_tokens,
    )
    cost = pricing.cost_usd(client.model, resp.usage)

    first = resp.text.strip().splitlines()[0].strip().upper() if resp.text.strip() else ""
    # Robust to "CORRECT", "INCORRECT", or leading punctuation/markdown.
    correct = first.startswith("CORRECT") and not first.startswith("INCORRECT")
    reason = ""
    lines = resp.text.strip().splitlines()
    if len(lines) > 1:
        reason = lines[1].strip()

    return JudgeVerdict(
        correct=correct,
        reason=reason,
        cost_usd=cost,
        tokens=resp.usage.total_tokens,
        exact_match=str(gold_answer).strip() in candidate,
    )
