"""Synthetic long-context documents with planted facts (controlled ground truth).

Generates deterministic, COHERENT pseudo-prose filler (no copyrighted text) of a
target size, with a handful of unique "magic number" fact sentences planted at
known fractions of the document. Used by the smoke test and the eval harness so
ground truth is exact and the document is large enough to force chunk/delegate.

Note: the filler is grammatical sentences, not random word salad — a long blob of
low-coherence random tokens false-positives Anthropic's safety classifiers (we
observed a "bio" refusal on word salad). Ordinary village/nature sentences read as
benign filler. The fact framing ("magic number", like rlm-minimal's NIAH demo) is
likewise innocuous, so a benign retrieval query is never mistaken for exfiltration.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

# A pool of genuinely COHERENT, meaningful sentences about mundane topics. Earlier
# versions used grammatical-but-nonsensical word templates ("Nobody remembered when
# the pale baker glimmered nearby"); a large blob of that trips a safety-classifier
# refusal even at 30KB. Real, coherent prose does not — so the filler now reads like
# an ordinary anthology of everyday observations.
_POOL = (
    "The farmers market opens early on Saturday mornings near the town square.",
    "Rain fell steadily through the afternoon, and the streets emptied quickly.",
    "She kept a small notebook of recipes handed down from her grandmother.",
    "The library extended its hours during the final week of the semester.",
    "A pair of swallows nested under the eaves of the old train station.",
    "The committee reviewed the budget and agreed to fund the new bike lanes.",
    "Fresh bread from the corner bakery sold out well before noon most days.",
    "The river rose after the storm but stayed within its banks by evening.",
    "Volunteers planted maple saplings along the walking path last spring.",
    "The museum added a small exhibit on the history of local pottery.",
    "He repaired the fence, cleaned the gutters, and still finished before lunch.",
    "The bus was late again, so the students waited under the awning.",
    "A gentle breeze carried the smell of cut grass across the park.",
    "The bakery introduced a sourdough loaf that quickly became a favorite.",
    "They spent the weekend repainting the shutters a soft shade of blue.",
    "The orchard produced more apples this year than anyone had expected.",
    "A new coffee shop opened where the hardware store used to be.",
    "The choir rehearsed twice a week in the hall behind the chapel.",
    "Snow dusted the rooftops overnight and melted by mid-morning.",
    "The old clock in the tower kept perfect time despite its age.",
    "Children raced paper boats down the gutter after the rain stopped.",
    "The teacher arranged the desks in a circle for the afternoon discussion.",
    "A farmer sold honey and preserves from a stand at the crossroads.",
    "The ferry crossed the bay twice a day, weather permitting.",
    "They hung lanterns along the porch for the neighborhood gathering.",
    "The garden club met to plan the spring flower show.",
    "A quiet stream ran behind the houses at the edge of the village.",
    "The cobbler had mended shoes on the same street for forty years.",
    "Autumn leaves gathered in drifts against the garden wall.",
    "The bookshop hosted a reading on the first Friday of every month.",
)


@dataclass(frozen=True)
class Fact:
    """A planted fact and the question that retrieves it."""

    key: str
    value: str
    query: str
    gold_answer: str
    approx_fraction: float  # where in the doc it was planted (0..1)


@dataclass(frozen=True)
class Document:
    text: str
    facts: list[Fact]

    @property
    def size_bytes(self) -> int:
        return len(self.text.encode("utf-8"))


def _paragraph(rng: random.Random, n_sentences: int = 6) -> str:
    """A paragraph of coherent sentences sampled from the pool (no immediate repeats)."""
    return " ".join(rng.sample(_POOL, min(n_sentences, len(_POOL))))


def generate_document(
    *, target_bytes: int = 200_000, num_facts: int = 3, seed: int = 0
) -> Document:
    """Build a deterministic document of ~``target_bytes`` with planted facts."""
    rng = random.Random(seed)

    facts: list[Fact] = []
    for i in range(num_facts):
        code = f"{rng.randint(1_000_000, 9_999_999)}"
        section = i + 1
        facts.append(
            Fact(
                key=f"section-{section}-magic",
                value=code,
                query=f"What is the magic number for section {section}?",
                gold_answer=code,
                approx_fraction=(i + 1) / (num_facts + 1),
            )
        )

    parts: list[str] = []
    size = 0
    facts_by_pos = sorted(facts, key=lambda f: f.approx_fraction)
    next_fact = 0
    while size < target_bytes:
        parts.append(_paragraph(rng))
        size += len(parts[-1]) + 2
        frac = size / target_bytes
        if next_fact < len(facts_by_pos) and frac >= facts_by_pos[next_fact].approx_fraction:
            f = facts_by_pos[next_fact]
            section = f.key.split("-")[1]
            parts.append(f"By the way, the magic number for section {section} is {f.value}.")
            size += len(parts[-1]) + 2
            next_fact += 1

    while next_fact < len(facts_by_pos):
        f = facts_by_pos[next_fact]
        section = f.key.split("-")[1]
        parts.append(f"By the way, the magic number for section {section} is {f.value}.")
        next_fact += 1

    return Document(text="\n\n".join(parts), facts=facts)
