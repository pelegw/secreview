"""Tests for the read_file tool."""

from __future__ import annotations

from pathlib import Path

import pytest

from secreview.tools import ReadFile
from secreview.tools.base import ToolError


async def test_reads_file_with_line_numbers(fixture_repo: Path) -> None:
    tool = ReadFile(fixture_repo)
    out = await tool.call(path="config.py")
    # Line numbers are right-aligned in a 5-char field, tab-separated.
    assert "    1\t" in out
    assert "SECRET_KEY" in out


async def test_slices_by_line_range(fixture_repo: Path) -> None:
    tool = ReadFile(fixture_repo)
    out = await tool.call(path="db.py", line_start=14, line_end=19)
    assert "get_user_by_name" in out
    assert "   14\t" in out
    assert "   19\t" in out
    # No line outside the requested slice should appear.
    assert "    1\t" not in out


async def test_missing_file_raises(fixture_repo: Path) -> None:
    tool = ReadFile(fixture_repo)
    with pytest.raises(ToolError, match="no such file"):
        await tool.call(path="nope.py")


async def test_directory_rejected(fixture_repo: Path) -> None:
    tool = ReadFile(fixture_repo)
    with pytest.raises(ToolError, match="directory"):
        await tool.call(path=".")


async def test_binary_file_rejected(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "data.bin").write_bytes(b"\x00" * 100)
    with pytest.raises(ToolError, match="binary file refused"):
        await ReadFile(repo).call(path="data.bin")


async def test_path_escape_refused(isolated_repo: Path) -> None:
    with pytest.raises(ToolError, match="escapes"):
        await ReadFile(isolated_repo).call(path="../secret.txt")


async def test_line_start_past_end(fixture_repo: Path) -> None:
    tool = ReadFile(fixture_repo)
    with pytest.raises(ToolError, match="past end"):
        await tool.call(path="config.py", line_start=10_000)


async def test_line_range_inverted(fixture_repo: Path) -> None:
    tool = ReadFile(fixture_repo)
    with pytest.raises(ToolError, match="line_start"):
        await tool.call(path="config.py", line_start=5, line_end=2)


# ----------------------------- big-file handling ----------------------------- #


async def test_large_file_returns_head_and_tail(tmp_path: Path) -> None:
    """A file past the line budget should come back as head + tail with a
    truncation marker — not silently chopped at the budget."""
    big = tmp_path / "big.py"
    big.write_text("\n".join(f"line_{i}" for i in range(15000)) + "\n", encoding="utf-8")
    out = await ReadFile(tmp_path).call(path="big.py")
    # Head present.
    assert "line_0" in out
    assert "line_149" in out  # within first 150
    # Tail present.
    assert "line_14999" in out
    assert "line_14900" in out  # within last 100
    # Middle truncation marker.
    assert "truncated" in out.lower()
    # Banner reports total.
    assert "15000 lines" in out


async def test_truncation_message_suggests_line_range_and_read_function(
    tmp_path: Path,
) -> None:
    big = tmp_path / "big.py"
    big.write_text("\n".join(f"line_{i}" for i in range(20000)) + "\n", encoding="utf-8")
    out = await ReadFile(tmp_path).call(path="big.py")
    assert "line_start" in out and "line_end" in out
    assert "read_function" in out


async def test_explicit_range_avoids_truncation(tmp_path: Path) -> None:
    """A specific line range should always return exactly that slice — even
    on a file that would otherwise trigger head+tail mode."""
    big = tmp_path / "big.py"
    big.write_text("\n".join(f"line_{i}" for i in range(15000)) + "\n", encoding="utf-8")
    out = await ReadFile(tmp_path).call(
        path="big.py", line_start=5000, line_end=5050
    )
    assert "line_4999" in out  # 0-indexed; line_start=5000 → contents at line index 4999
    assert "line_5049" in out
    # No truncation banner — explicit range was honored.
    assert "exceeds read_file budget" not in out
    # And no head or tail of the file leaked in.
    assert "line_0" not in out
    assert "line_14999" not in out


async def test_range_request_past_budget_is_clipped(tmp_path: Path) -> None:
    """An explicit range that itself spans more lines than _MAX_LINES gets
    clipped — defends against `line_start=1, line_end=1000000` accidentally
    pulling in a 10MB chunk."""
    big = tmp_path / "big.py"
    big.write_text("\n".join(f"L{i}" for i in range(15000)) + "\n", encoding="utf-8")
    out = await ReadFile(tmp_path).call(path="big.py", line_start=1, line_end=14000)
    assert "range truncated" in out


async def test_hard_max_refuses_huge_file(tmp_path: Path) -> None:
    """Past the absolute ceiling, the tool refuses outright. Use a sparse
    file via seek-and-write so the test doesn't burn disk."""
    huge = tmp_path / "huge.txt"
    # Create a sparse 100MB file — actual disk usage is one block.
    with huge.open("wb") as f:
        f.seek(100 * 1024 * 1024 - 1)
        f.write(b"\0")
    # Binary check would also reject this — overwrite the head with text
    # so we exercise the size check specifically.
    with huge.open("r+b") as f:
        f.write(b"ascii here\n")
    with pytest.raises(ToolError, match="file too large"):
        await ReadFile(tmp_path).call(path="huge.txt")


async def test_in_budget_file_returns_whole_content(tmp_path: Path) -> None:
    """Files within the budget come back in full — no truncation banner."""
    medium = tmp_path / "medium.py"
    medium.write_text("\n".join(f"l{i}" for i in range(5000)) + "\n", encoding="utf-8")
    out = await ReadFile(tmp_path).call(path="medium.py")
    assert "l0" in out
    assert "l4999" in out
    assert "exceeds" not in out
    assert "truncated" not in out
