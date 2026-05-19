"""read_file — fetch a slice of a file, prefixed with line numbers.

Sized for codebases where individual files routinely run 300-400KB. Files
that exceed the budget come back as head + tail with a clear truncation
marker — the marker drives the model toward `line_start`/`line_end` slices
or `read_function`, rather than silently chopping content the model can't
see.
"""

from __future__ import annotations

from pathlib import Path

from ..scope import Scope
from .base import Tool, ToolError, ensure_in_scope, safe_resolve

# Bytes read to sniff for binary. Same buffer Git uses heuristically.
_BINARY_SNIFF_BYTES = 8192

# Budget for a single full-content read. Above either limit, we fall back to
# head+tail mode. Sized so that 300-400KB / 5-10K-line source files come
# through whole; only outlier files force the model to read by range.
_MAX_LINES = 10_000
_MAX_BYTES = 500_000

# When the file exceeds the budget, show this much from each end.
_HEAD_LINES = 150
_TAIL_LINES = 100

# Absolute ceiling — refuse anything bigger even for head+tail mode. Past
# this, the file is almost certainly a dump/lockfile/binary the model
# shouldn't be reasoning about anyway.
_HARD_MAX_BYTES = 50_000_000  # 50MB


class ReadFile(Tool):
    name = "read_file"
    description = (
        "Read a text file from the repository, returning the contents with leading "
        "line numbers. For large files (>500KB or >10K lines), only the head and "
        "tail are returned with a truncation marker — use line_start/line_end to "
        "read a specific range, or read_function for symbol-targeted reads. Binary "
        "files and files >50MB are refused."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Repo-relative path (e.g. 'src/db.py').",
            },
            "line_start": {
                "type": "integer",
                "minimum": 1,
                "description": "Optional first line (inclusive). Default 1.",
            },
            "line_end": {
                "type": "integer",
                "minimum": 1,
                "description": (
                    "Optional last line (inclusive). Default end-of-file. "
                    "Use this with line_start to slice large files instead "
                    "of relying on head+tail truncation."
                ),
            },
        },
        "required": ["path"],
        "additionalProperties": False,
    }

    def __init__(self, repo_root: Path, scope: Scope | None = None) -> None:
        self.repo_root = repo_root
        self.scope = scope or Scope.all()

    async def call(
        self,
        path: str,
        line_start: int | None = None,
        line_end: int | None = None,
    ) -> str:
        target = safe_resolve(self.repo_root, path)
        if not target.exists():
            raise ToolError(f"no such file: {path}")
        if target.is_dir():
            raise ToolError(f"path is a directory, use list_dir: {path}")
        ensure_in_scope(self.repo_root, target, self.scope, is_dir=False)

        size_bytes = target.stat().st_size
        if size_bytes > _HARD_MAX_BYTES:
            raise ToolError(
                f"file too large: {path} is {_human_bytes(size_bytes)} "
                f"(hard limit {_human_bytes(_HARD_MAX_BYTES)}); refusing to read"
            )

        head = target.read_bytes()[:_BINARY_SNIFF_BYTES]
        if b"\x00" in head:
            raise ToolError(f"binary file refused: {path}")

        text = target.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        total_lines = len(lines)

        # Explicit range: honor it exactly, no head+tail games.
        if line_start is not None or line_end is not None:
            return _render_explicit_range(path, lines, total_lines, line_start, line_end)

        # No range. If the file fits the budget, return it whole.
        if total_lines <= _MAX_LINES and size_bytes <= _MAX_BYTES:
            return _render_lines(lines, start=1)

        # Otherwise: head + tail with guidance.
        return _render_head_tail(path, lines, total_lines, size_bytes)


# ----------------------------- rendering helpers ----------------------------- #


def _render_lines(lines: list[str], *, start: int) -> str:
    """Format a list of lines with right-aligned line numbers."""
    return "\n".join(f"{i:>5}\t{line}" for i, line in enumerate(lines, start=start))


def _render_explicit_range(
    path: str,
    lines: list[str],
    total_lines: int,
    line_start: int | None,
    line_end: int | None,
) -> str:
    if line_start is None:
        line_start = 1
    if line_start > total_lines:
        raise ToolError(
            f"line_start {line_start} past end of file ({total_lines} lines)"
        )
    if line_end is None:
        line_end = total_lines
    if line_start > line_end:
        raise ToolError(f"line_start {line_start} > line_end {line_end}")

    slice_lines = lines[line_start - 1 : line_end]
    # Even explicit ranges get a defensive cap — a request for a million
    # lines should clip, not blow context.
    if len(slice_lines) > _MAX_LINES:
        slice_lines = slice_lines[:_MAX_LINES]
        trailer = (
            f"\n... (range truncated to {_MAX_LINES} lines; "
            f"narrow line_start/line_end further)"
        )
    else:
        trailer = ""
    return _render_lines(slice_lines, start=line_start) + trailer


def _render_head_tail(
    path: str, lines: list[str], total_lines: int, size_bytes: int
) -> str:
    """File exceeds budget — show first _HEAD_LINES + last _TAIL_LINES with
    an explicit message about how to read the middle."""
    head = lines[:_HEAD_LINES]
    tail_start = max(total_lines - _TAIL_LINES + 1, _HEAD_LINES + 1)
    tail = lines[tail_start - 1 :]

    middle_skipped = tail_start - (_HEAD_LINES + 1)
    if middle_skipped <= 0:
        # Edge case: file just barely over the byte budget but not the line
        # budget. Render whole.
        return _render_lines(lines, start=1)

    banner = (
        f"# File {path}: {total_lines} lines, {_human_bytes(size_bytes)} — "
        f"exceeds read_file budget ({_MAX_LINES} lines / "
        f"{_human_bytes(_MAX_BYTES)}).\n"
        f"# Showing first {_HEAD_LINES} + last {len(tail)} lines. To read "
        f"the omitted middle, call:\n"
        f"#   read_file(path={path!r}, line_start=N, line_end=M)\n"
        f"# To read a specific function (Python only), call:\n"
        f"#   read_function(path={path!r}, name=...)"
    )
    middle = f"\n... [{middle_skipped} lines truncated] ...\n"
    return (
        banner
        + "\n"
        + _render_lines(head, start=1)
        + middle
        + _render_lines(tail, start=tail_start)
    )


def _human_bytes(n: int) -> str:
    val = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if val < 1024 or unit == "GB":
            return f"{int(val)}B" if unit == "B" else f"{val:.1f}{unit}"
        val /= 1024
    return f"{val:.1f}GB"  # unreachable
