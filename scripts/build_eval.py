"""Generate a synthetic document + eval JSONL, and print a cost estimate.

    uv run python scripts/build_eval.py --out-dir eval_data --target-kb 60

Then run the (LIVE) harness:

    uv run rlm-lab eval --doc eval_data/doc.txt --items eval_data/items.jsonl
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rlm_lab.config import load_config
from rlm_lab.eval import items_from_document, write_items
from rlm_lab.pricing import Pricing
from rlm_lab.synthetic import generate_document


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="eval_data")
    ap.add_argument("--target-kb", type=int, default=60)
    ap.add_argument("--num-facts", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    doc = generate_document(target_bytes=args.target_kb * 1024, num_facts=args.num_facts,
                            seed=args.seed)
    items = items_from_document(doc)
    (out / "doc.txt").write_text(doc.text, encoding="utf-8")
    write_items(items, out / "items.jsonl")

    print(f"document: {doc.size_bytes:,} bytes -> {out/'doc.txt'}")
    print(f"items:    {len(items)} -> {out/'items.jsonl'}")
    for it in items:
        print(f"   Q: {it.query}  (gold {it.gold_answer})")

    # Rough cost estimate: vanilla stuffs the whole doc per query (dominant cost).
    pricing = Pricing.from_toml(cfg.pricing_path)
    root_in = pricing.price_for(cfg.models.root).input
    doc_tokens = len(doc.text) // 4  # heuristic
    vanilla_each = doc_tokens * root_in / 1e6
    n = len(items)
    print("\nrough LIVE cost estimate (heuristic tokens):")
    print(f"  vanilla: ~${vanilla_each:.4f}/query x {n} = ~${vanilla_each*n:.4f} "
          f"(stuffs the whole {doc_tokens:,}-tok doc each time)")
    print(f"  RLM:     ~$0.02/query x {n} = ~${0.02*n:.4f} (grep+read short-circuits)")
    print(f"  judge:   ~$0.002/answer x {n*2} = ~${0.002*n*2:.4f}")
    total = vanilla_each * n + 0.02 * n + 0.002 * n * 2
    print(f"  TOTAL:   ~${total:.4f}  (each query bounded by the ${cfg.budget.max_cost_usd:.2f} cap)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
