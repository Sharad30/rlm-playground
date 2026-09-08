"""Smoke tests for the CLI wiring."""

from __future__ import annotations

from rlm_lab.cli import main


def test_report_on_empty_dir(tmp_path, capsys):
    rc = main(["report", "--runs-dir", str(tmp_path)])
    assert rc == 0
    assert "No runs found" in capsys.readouterr().out


def test_ask_requires_file_and_query():
    # argparse enforces required args before any live client is built (no spend).
    import pytest

    with pytest.raises(SystemExit):
        main(["ask"])


def test_compare_requires_file_and_query():
    import pytest

    with pytest.raises(SystemExit):
        main(["compare"])
