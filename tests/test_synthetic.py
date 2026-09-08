"""Tests for the synthetic document generator (deterministic, no network)."""

from __future__ import annotations

from rlm_lab.synthetic import generate_document


def test_is_deterministic_for_a_seed():
    a = generate_document(target_bytes=20_000, seed=7)
    b = generate_document(target_bytes=20_000, seed=7)
    assert a.text == b.text
    assert [f.value for f in a.facts] == [f.value for f in b.facts]


def test_different_seeds_differ():
    a = generate_document(target_bytes=20_000, seed=1)
    b = generate_document(target_bytes=20_000, seed=2)
    assert a.text != b.text


def test_hits_target_size_approximately():
    doc = generate_document(target_bytes=50_000, seed=0)
    assert doc.size_bytes >= 50_000
    assert doc.size_bytes < 50_000 + 2_000  # doesn't massively overshoot


def test_every_fact_is_present_and_retrievable():
    doc = generate_document(target_bytes=30_000, num_facts=3, seed=0)
    assert len(doc.facts) == 3
    for f in doc.facts:
        assert f.value in doc.text  # planted
        assert f.gold_answer == f.value
        assert f.query  # has a retrieval question


def test_facts_are_spread_not_all_at_the_end():
    doc = generate_document(target_bytes=60_000, num_facts=3, seed=0)
    positions = [doc.text.find(f.value) for f in doc.facts]
    assert all(p >= 0 for p in positions)
    # First planted fact should be well before the end of the document.
    assert min(positions) < doc.size_bytes * 0.5
