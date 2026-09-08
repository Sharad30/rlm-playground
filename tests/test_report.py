"""Tests for the report aggregation + rendering."""

from __future__ import annotations

import json

from rlm_lab.report import _percentile, load_runs, render_report


def test_percentile_basics():
    assert _percentile([], 50) == 0.0
    assert _percentile([42.0], 95) == 42.0
    vals = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert _percentile(vals, 50) == 30.0
    assert _percentile(vals, 95) == 50.0


def _make_run(base, name, *, cost, latencies, reason="final", exceeded=False):
    d = base / name
    d.mkdir()
    (d / "ledger.json").write_text(
        json.dumps(
            {
                "query_id": name,
                "total_cost_usd": cost,
                "root_cost_usd": cost * 0.7,
                "sub_cost_usd": cost * 0.3,
                "total_tokens": 1000,
                "root_input_tokens": 400,
                "root_output_tokens": 100,
                "sub_input_tokens": 400,
                "sub_output_tokens": 100,
                "iterations": 3,
                "num_sub_calls": 4,
                "wall_time_s": 12.0,
                "budget_exceeded": exceeded,
                "termination_reason": reason,
            }
        )
    )
    with open(d / "calls.jsonl", "w") as fh:
        for ms in latencies:
            fh.write(json.dumps({"latency_ms": ms}) + "\n")


def test_load_runs_reads_ledgers_and_latencies(tmp_path):
    _make_run(tmp_path, "2026-07-05_00-00-00", cost=0.02, latencies=[100, 200, 300])
    _make_run(tmp_path, "2026-07-05_00-01-00", cost=0.05, latencies=[50])
    runs = load_runs(tmp_path)
    assert len(runs) == 2
    r0 = runs[0]
    assert r0.total_cost_usd == 0.02
    assert r0.latency_p50_ms == 200
    assert r0.latency_p95_ms == 300
    assert r0.root_tokens == 500


def test_load_runs_skips_dirs_without_ledger(tmp_path):
    (tmp_path / "empty").mkdir()
    _make_run(tmp_path, "good", cost=0.01, latencies=[10])
    assert [r.run for r in load_runs(tmp_path)] == ["good"]


def test_load_runs_missing_dir_returns_empty(tmp_path):
    assert load_runs(tmp_path / "does-not-exist") == []


def test_render_empty():
    assert "No runs found" in render_report([])


def test_render_includes_cumulative_and_budget_marker(tmp_path):
    _make_run(tmp_path, "a", cost=0.02, latencies=[100], reason="budget", exceeded=True)
    _make_run(tmp_path, "b", cost=0.05, latencies=[200])
    out = render_report(load_runs(tmp_path))
    assert "cumulative spend $0.0700" in out
    assert "!budget" in out  # budget-exceeded marker
