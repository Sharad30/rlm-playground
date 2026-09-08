"""Tiny evaluation harness: run RLM + baselines over {query, gold} items on one
document, score with a metered LLM-as-judge, and emit a cost-vs-quality table."""

from .dataset import EvalItem, items_from_document, load_items, write_items
from .harness import EvalReport, MethodSummary, render_eval, run_eval
from .judge import JudgeVerdict, judge_answer

__all__ = [
    "EvalItem",
    "EvalReport",
    "JudgeVerdict",
    "MethodSummary",
    "items_from_document",
    "judge_answer",
    "load_items",
    "render_eval",
    "run_eval",
    "write_items",
]
