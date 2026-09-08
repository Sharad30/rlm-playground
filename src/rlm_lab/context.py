"""ContextObject protocol + Phase-1 TextContext (with Phase 2/3 stubs).

A ContextObject is what the RLM loop receives instead of raw text. It exposes:
  * ``metadata()`` -> a SHORT string the root LM is allowed to see (length +
    head/tail preview). This is the only view of the payload the root ever gets.
  * ``payload()``  -> the full data, handed to the sandbox and bound to ``ctx``.

Keeping metadata bounded is what enforces the core invariant: the root's message
history can never contain the full input. Phase 2/3 modalities implement the same
protocol so the loop and Meter never change when they land — their extra tools
(``vlm_query``, ``sample_frames``) are injected into the REPL, not the root prompt.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class ContextObject(Protocol):
    """The modality-agnostic view the RLM loop depends on."""

    def metadata(self) -> str:
        """A short, bounded description safe to put in the root's prompt."""
        ...

    def payload(self) -> str:
        """The full data to bind to the sandbox ``ctx`` variable."""
        ...


class TextContext:
    """Phase 1: a plain-text document.

    ``metadata()`` reveals only the length and a bounded head/tail preview, never
    the middle — so a fact planted mid-document cannot leak into the root prompt.
    """

    modality = "text"

    def __init__(self, text: str, *, head_chars: int = 800, tail_chars: int = 800) -> None:
        self._text = text
        self._head_chars = head_chars
        self._tail_chars = tail_chars

    def payload(self) -> str:
        return self._text

    def metadata(self) -> str:
        n = len(self._text)
        head = self._text[: self._head_chars]
        tail = self._text[-self._tail_chars :] if n > self._tail_chars else ""
        lines = [
            f"[TextContext] {n:,} characters, bound to the REPL variable `ctx`.",
            f"HEAD (first {len(head)} chars):",
            head,
        ]
        if tail and n > self._head_chars + self._tail_chars:
            lines += [f"...\nTAIL (last {len(tail)} chars):", tail]
        return "\n".join(lines)

    def __len__(self) -> int:
        return len(self._text)


def as_context(obj: ContextObject | str) -> ContextObject:
    """Coerce a bare string into a TextContext; pass ContextObjects through."""
    if isinstance(obj, str):
        return TextContext(obj)
    return obj


# --------------------------------------------------------------------------
# Phase 2/3 stubs — interfaces borrowed from sanjaya's toolkits. These raise
# until implemented; the point is that the loop/Meter shape does not change.
# --------------------------------------------------------------------------


class ImageContext:
    """Phase 2 stub: scanned pages / images analyzed via a sub-VLM.

    Intended shape (mirrors sanjaya's image toolkit):
      * ``payload()`` -> a manifest of page image paths bound to ``ctx``.
      * ``metadata()`` -> page count + per-page size/EXIF summary.
      * REPL-injected tools: ``vlm_query(image, prompt) -> str`` (targeted VLM
        question) and ``list_pages() -> list[dict]``.

    The Meter treats VLM calls as another metered role (image tokens priced per
    model). Core loop unchanged.
    """

    modality = "image"

    def __init__(self, *args, **kwargs) -> None:
        raise NotImplementedError("ImageContext (Phase 2) is not implemented yet.")


class VideoContext:
    """Phase 3 stub: video analyzed via progressive temporal windowing.

    Intended shape (mirrors sanjaya's video toolkit):
      * ``metadata()`` -> duration, fps, resolution, transcript availability.
      * REPL-injected tools: ``sample_frames(t0, t1, n) -> list[frame]``,
        ``caption_frames(frames) -> list[str]`` (cheap sub-VLM captioning), and
        ``vlm_query(frames, prompt) -> str`` (targeted).

    Captioning/VLM calls are metered roles; core loop unchanged.
    """

    modality = "video"

    def __init__(self, *args, **kwargs) -> None:
        raise NotImplementedError("VideoContext (Phase 3) is not implemented yet.")
