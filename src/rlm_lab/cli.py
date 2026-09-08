"""rlm-lab command-line interface.

``report`` aggregates cost across runs. ``ask`` runs the RLM on a document and
``compare`` runs RLM vs the vanilla baseline — both LIVE (they spend money).
"""

from __future__ import annotations

import argparse
import sys

from .config import load_config
from .report import load_runs, render_report


def _cmd_report(args: argparse.Namespace) -> int:
    cfg = load_config()
    runs_dir = args.runs_dir or cfg.runs_dir
    print(render_report(load_runs(runs_dir)))
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    """Run the RLM over a document (LIVE — spends money)."""
    if not args.file or not args.query:
        print("ask requires --file and --query", file=sys.stderr)
        return 2
    from pathlib import Path

    from .clients.anthropic import AnthropicClient
    from .context import TextContext
    from .rlm import rlm_completion

    cfg = load_config()
    text = Path(args.file).read_text(encoding="utf-8")
    root = AnthropicClient(cfg.models.root, max_tokens=cfg.max_tokens)
    sub = AnthropicClient(cfg.models.sub, max_tokens=cfg.max_tokens)
    res = rlm_completion(args.query, TextContext(text), cfg, root_client=root, sub_client=sub)

    s = res.ledger
    print(res.answer)
    print(
        f"\n[${s.total_cost_usd:.4f} | {s.total_tokens:,} tok | {s.iterations} iters "
        f"| {s.num_sub_calls} sub-calls | {s.wall_time_s:.0f}s | term={res.termination_reason}]",
        file=sys.stderr,
    )
    if res.trajectory_path:
        print(f"trajectory: {res.trajectory_path}", file=sys.stderr)
    return 0


def _rlm_line(s) -> str:
    return (f"[${s.total_cost_usd:.4f} | {s.total_tokens:,} tok | {s.iterations} iters "
            f"| {s.num_sub_calls} sub-calls | {s.wall_time_s:.0f}s]")


def _cmd_compare(args: argparse.Namespace) -> int:
    """Run RLM vs the vanilla baseline on the same document (LIVE — spends money)."""
    from pathlib import Path

    from .baselines import vanilla_completion
    from .clients.anthropic import AnthropicClient
    from .context import TextContext
    from .rlm import rlm_completion

    cfg = load_config()
    ctx = TextContext(Path(args.file).read_text(encoding="utf-8"))
    root = AnthropicClient(cfg.models.root, max_tokens=cfg.max_tokens)
    sub = AnthropicClient(cfg.models.sub, max_tokens=cfg.max_tokens)

    print("Running RLM...", file=sys.stderr)
    rlm = rlm_completion(args.query, ctx, cfg, root_client=root, sub_client=sub)
    print("Running vanilla baseline...", file=sys.stderr)
    van = vanilla_completion(args.query, ctx, cfg, client=root)

    print("=== RLM ===")
    print(rlm.answer)
    print(_rlm_line(rlm.ledger) + f" term={rlm.termination_reason}")
    print("\n=== VANILLA (single stuffed call) ===")
    print(van.answer)
    v = van.ledger
    trunc = "  TRUNCATED (lossy)" if van.truncated else ""
    print(f"[${v.total_cost_usd:.4f} | {v.total_tokens:,} tok | 1 call]{trunc}")

    rc, vc = rlm.ledger.total_cost_usd, v.total_cost_usd
    print("\n=== COMPARISON ===")
    print(f"cost:   RLM ${rc:.4f}  vs  vanilla ${vc:.4f}  "
          f"({'RLM cheaper' if rc < vc else 'vanilla cheaper'} by ${abs(rc-vc):.4f})")
    if van.truncated:
        print("note:   vanilla had to DROP context (document > single-call limit); "
              "RLM read all of it.")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    """Run the eval harness: RLM + vanilla over {query,gold} items, judged (LIVE)."""
    from pathlib import Path

    from .clients.anthropic import AnthropicClient
    from .eval import load_items, render_eval, run_eval

    cfg = load_config()
    document = Path(args.doc).read_text(encoding="utf-8")
    items = load_items(args.items)
    methods = tuple(m.strip() for m in args.methods.split(",") if m.strip())

    root = AnthropicClient(cfg.models.root, max_tokens=cfg.max_tokens)
    sub = AnthropicClient(cfg.models.sub, max_tokens=cfg.max_tokens)
    judge = AnthropicClient(cfg.models.judge, max_tokens=256)

    print(f"Evaluating {len(items)} item(s) x {len(methods)} method(s) "
          f"({', '.join(methods)})...", file=sys.stderr)
    report = run_eval(document, items, cfg, root_client=root, sub_client=sub,
                      judge_client=judge, methods=methods, write_trajectory=True)
    print(render_eval(report))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rlm-lab", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_report = sub.add_parser("report", help="Cost/token report across all runs")
    p_report.add_argument("--runs-dir", default=None, help="Override the runs/ directory")
    p_report.set_defaults(func=_cmd_report)

    p_ask = sub.add_parser("ask", help="Ask the RLM about a document (LIVE — spends money)")
    p_ask.add_argument("--file", required=True)
    p_ask.add_argument("--query", required=True)
    p_ask.set_defaults(func=_cmd_ask)

    p_compare = sub.add_parser("compare", help="RLM vs vanilla baseline (LIVE — spends money)")
    p_compare.add_argument("--file", required=True)
    p_compare.add_argument("--query", required=True)
    p_compare.set_defaults(func=_cmd_compare)

    p_eval = sub.add_parser("eval", help="Eval harness: RLM+vanilla over items, judged (LIVE)")
    p_eval.add_argument("--doc", required=True, help="Document file")
    p_eval.add_argument("--items", required=True, help="JSONL of {query, gold_answer}")
    p_eval.add_argument("--methods", default="rlm,vanilla", help="Comma list: rlm,vanilla")
    p_eval.set_defaults(func=_cmd_eval)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
