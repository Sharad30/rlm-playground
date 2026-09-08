"""Eval dataset: a small JSONL of {query, gold_answer} against one document."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ..synthetic import Document


@dataclass(frozen=True)
class EvalItem:
    query: str
    gold_answer: str

    def to_dict(self) -> dict:
        return {"query": self.query, "gold_answer": self.gold_answer}


def load_items(path: str | Path) -> list[EvalItem]:
    """Load {query, gold_answer} items from a JSONL file (blank lines skipped)."""
    items: list[EvalItem] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        items.append(EvalItem(query=obj["query"], gold_answer=str(obj["gold_answer"])))
    return items


def write_items(items: list[EvalItem], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it.to_dict()) + "\n")


def items_from_document(doc: Document) -> list[EvalItem]:
    """Build one eval item per planted fact in a synthetic Document."""
    return [EvalItem(query=f.query, gold_answer=f.gold_answer) for f in doc.facts]
