"""Locate a quoted code anchor in a file and derive its line range.

The model quotes the exact buggy code (which it does reliably); the harness
computes the line numbers by searching for that text (which the model does NOT
do reliably). This removes the off-by-N / wrong-line / too-broad citation class
structurally: line numbers become an output, never a model-typed input.
"""

from __future__ import annotations


class AnchorNotFound(ValueError):
    """The quoted anchor does not appear in the file (verbatim or normalized)."""


def _exact_spans(lines: list[str], anchor: str) -> list[tuple[int, int]]:
    """1-based (start, end) line spans where `anchor` appears verbatim. Handles
    multi-line anchors via character offset in the joined text."""
    needle = anchor.strip("\n")
    if not needle:
        return []
    text = "\n".join(lines)
    spans: list[tuple[int, int]] = []
    start = 0
    while True:
        idx = text.find(needle, start)
        if idx == -1:
            break
        start_line = text.count("\n", 0, idx) + 1
        end_line = start_line + needle.count("\n")
        spans.append((start_line, end_line))
        start = idx + 1
    return spans


def _normalized_spans(lines: list[str], anchor: str) -> list[tuple[int, int]]:
    """Fallback: match a contiguous window of lines ignoring indentation /
    trailing whitespace (the model often re-quotes with different leading
    spaces). Leading/trailing blank anchor lines are dropped."""
    a = [ln.rstrip() for ln in anchor.split("\n")]
    while a and not a[0].strip():
        a.pop(0)
    while a and not a[-1].strip():
        a.pop()
    if not a:
        return []
    a_strip = [x.strip() for x in a]
    n = len(a_strip)
    spans: list[tuple[int, int]] = []
    for i in range(len(lines) - n + 1):
        if [lines[i + k].strip() for k in range(n)] == a_strip:
            spans.append((i + 1, i + n))
    return spans


def locate_anchor(
    lines: list[str], anchor: str, line_hint: int | None = None
) -> tuple[int, int]:
    """Return the 1-based (line_start, line_end) of `anchor` in `lines`.

    Tries verbatim match first, then an indentation-insensitive line-window
    match. When the anchor occurs more than once, `line_hint` disambiguates by
    nearest occurrence. Raises AnchorNotFound if it isn't present at all.
    """
    spans = _exact_spans(lines, anchor) or _normalized_spans(lines, anchor)
    if not spans:
        raise AnchorNotFound(
            "anchor text not found in file; quote the exact code (a line that "
            "demonstrates the bug), copied verbatim from the file"
        )
    if len(spans) > 1 and line_hint is not None:
        return min(spans, key=lambda s: abs(s[0] - line_hint))
    return spans[0]
