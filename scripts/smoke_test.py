"""Milestone-4 live smoke test.

Generates a synthetic ~200KB document with a planted fact, prints a COST ESTIMATE,
and only runs the live RLM when invoked with ``--go`` (which spends money). Without
``--go`` it makes at most free ``count_tokens`` calls and exits.

    uv run python scripts/smoke_test.py            # estimate only, no spend
    uv run python scripts/smoke_test.py --go       # execute the live smoke test
"""

from __future__ import annotations

import argparse
import sys

from rlm_lab.config import load_config
from rlm_lab.context import TextContext
from rlm_lab.pricing import Pricing
from rlm_lab.prompts import initial_user_message, root_system_prompt
from rlm_lab.synthetic import generate_document


def _heuristic_tokens(text: str) -> int:
    return max(1, len(text) // 4)  # ~4 chars/token; rough fallback only


def _count_or_estimate(cfg, doc, ctx):
    """Return (doc_tokens, root_first_tokens, method) using free count_tokens if
    the API is reachable, else a local heuristic (no key / offline)."""
    system = root_system_prompt()
    first_user = initial_user_message(ctx.metadata(), doc.facts[0].query)
    try:
        from rlm_lab.clients.anthropic import AnthropicClient

        root = AnthropicClient(cfg.models.root)
        doc_tokens = root.count_tokens(messages=[{"role": "user", "content": doc.text}])
        root_first = root.count_tokens(
            messages=[{"role": "user", "content": first_user}], system=system, cache_system=True
        )
        return doc_tokens, root_first, "count_tokens (exact)"
    except Exception as exc:  # noqa: BLE001
        print(f"  (count_tokens unavailable: {type(exc).__name__}; using heuristic)")
        return (
            _heuristic_tokens(doc.text),
            _heuristic_tokens(system + first_user),
            "heuristic (~4 chars/tok)",
        )


def _estimate(cfg, doc_tokens, root_first, iters=6):
    """Rough cost band. Real cost is model-dependent but hard-capped by the budget."""
    pricing = Pricing.from_toml(cfg.pricing_path)
    root_p = pricing.price_for(cfg.models.root)
    sub_p = pricing.price_for(cfg.models.sub)

    # Vanilla baseline: stuff the whole doc into one root call.
    vanilla = (doc_tokens * root_p.input + 400 * root_p.output) / 1e6

    # RLM typical: root pays a small growing prompt per iteration; the sub-LM
    # ingests roughly one pass over the document (chunked) plus small outputs.
    root_in = root_first * iters * 2  # generous: history grows each turn
    root_out = 250 * iters
    sub_in = doc_tokens  # ~one pass through the sub-LM
    sub_out = 40 * 12  # ~12 chunk answers
    rlm = (root_in * root_p.input + root_out * root_p.output
           + sub_in * sub_p.input + sub_out * sub_p.output) / 1e6
    return vanilla, rlm


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--go", action="store_true", help="execute the live RLM (SPENDS money)")
    ap.add_argument("--target-kb", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config()
    doc = generate_document(target_bytes=args.target_kb * 1024, num_facts=3, seed=args.seed)
    ctx = TextContext(doc.text)
    fact = doc.facts[0]

    print(f"Synthetic document: {doc.size_bytes:,} bytes (~{doc.size_bytes/1024:.0f} KB), "
          f"{len(doc.facts)} planted facts")
    print(f"Query:  {fact.query}")
    print(f"Gold:   {fact.gold_answer}")
    print(f"Models: root={cfg.models.root}  sub={cfg.models.sub}")
    print(f"Budget: max_cost_usd=${cfg.budget.max_cost_usd:.2f}  "
          f"max_iters={cfg.budget.max_iterations}  max_sub_calls={cfg.budget.max_sub_calls}")

    print("\nEstimating cost...")
    doc_tokens, root_first, method = _count_or_estimate(cfg, doc, ctx)
    vanilla, rlm = _estimate(cfg, doc_tokens, root_first)
    print(f"  token method:        {method}")
    print(f"  document tokens:     ~{doc_tokens:,}")
    print(f"  vanilla (stuffed):   ~${vanilla:.4f}  (single {cfg.models.root} call, doc in prompt)")
    print(f"  RLM typical est.:    ~${rlm:.4f}  (root iterates; sub-LM does the reading)")
    print(f"  RLM HARD CAP:         ${cfg.budget.max_cost_usd:.2f}  (budget guard stops the run)")

    if not args.go:
        print("\nNo spend performed. Re-run with --go to execute the live smoke test.")
        return 0

    print("\n--go set: running the LIVE RLM now (this spends money)...\n")
    from rlm_lab.clients.anthropic import AnthropicClient
    from rlm_lab.rlm import rlm_completion

    root = AnthropicClient(cfg.models.root, max_tokens=cfg.max_tokens)
    sub = AnthropicClient(cfg.models.sub, max_tokens=cfg.max_tokens)
    res = rlm_completion(fact.query, ctx, cfg, root_client=root, sub_client=sub)

    s = res.ledger
    correct = fact.gold_answer in res.answer
    print(f"ANSWER: {res.answer!r}")
    print(f"CORRECT: {correct}  (gold={fact.gold_answer})")
    print(f"[${s.total_cost_usd:.4f} | {s.total_tokens:,} tok | {s.iterations} iters "
          f"| {s.num_sub_calls} sub-calls | {s.wall_time_s:.0f}s | term={res.termination_reason}]")
    print(f"cache: read {s.cache_read_tokens:,} / write {s.cache_write_tokens:,} tokens")
    print(f"trajectory: {res.trajectory_path}")
    return 0 if correct else 1


if __name__ == "__main__":
    sys.exit(main())
