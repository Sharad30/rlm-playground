"""Tests for ContextObject / TextContext and Phase 2/3 stubs."""

from __future__ import annotations

import pytest

from rlm_lab.context import (
    ContextObject,
    ImageContext,
    TextContext,
    VideoContext,
    as_context,
)


def test_textcontext_conforms_to_protocol():
    assert isinstance(TextContext("hi"), ContextObject)


def test_payload_is_full_text():
    tc = TextContext("abcdef")
    assert tc.payload() == "abcdef"
    assert len(tc) == 6


def test_metadata_hides_the_middle():
    sentinel = "SECRET"
    text = ("a" * 2000) + sentinel + ("b" * 2000)
    tc = TextContext(text, head_chars=100, tail_chars=100)
    meta = tc.metadata()
    assert sentinel not in meta  # the middle is never in metadata
    assert "4,006 characters" in meta
    assert "a" * 100 in meta  # head shown
    assert "b" * 100 in meta  # tail shown


def test_metadata_short_text_has_no_tail_section():
    meta = TextContext("short", head_chars=800, tail_chars=800).metadata()
    assert "TAIL" not in meta
    assert "short" in meta


def test_as_context_wraps_str_and_passes_through():
    assert isinstance(as_context("hi"), TextContext)
    tc = TextContext("hi")
    assert as_context(tc) is tc


def test_phase2_3_stubs_raise():
    with pytest.raises(NotImplementedError):
        ImageContext()
    with pytest.raises(NotImplementedError):
        VideoContext()
