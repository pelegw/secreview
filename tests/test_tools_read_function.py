"""Tests for the read_function tool."""

from __future__ import annotations

from pathlib import Path

import pytest

from secreview.tools import ReadFunction
from secreview.tools.base import ToolError


async def test_finds_top_level_function(fixture_repo: Path) -> None:
    out = await ReadFunction(fixture_repo).call(path="db.py", name="get_user_by_name")
    assert "def get_user_by_name" in out
    assert "SELECT * FROM users" in out
    # The function spans 14–19 per GROUND_TRUTH.md.
    assert "   14\t" in out
    assert "   19\t" in out


async def test_finds_method(tmp_path: Path) -> None:
    (tmp_path / "m.py").write_text(
        "class Foo:\n    def bar(self):\n        return 1\n", encoding="utf-8"
    )
    out = await ReadFunction(tmp_path).call(path="m.py", name="Foo.bar")
    assert "def bar" in out


async def test_missing_function_raises(fixture_repo: Path) -> None:
    with pytest.raises(ToolError, match="not found"):
        await ReadFunction(fixture_repo).call(path="db.py", name="does_not_exist")


async def test_non_python_rejected(fixture_repo: Path) -> None:
    with pytest.raises(ToolError, match="supports .py only"):
        await ReadFunction(fixture_repo).call(path="README.md", name="x")


async def test_missing_file_raises(fixture_repo: Path) -> None:
    with pytest.raises(ToolError, match="no such file"):
        await ReadFunction(fixture_repo).call(path="nope.py", name="x")


async def test_syntax_error_reports(tmp_path: Path) -> None:
    (tmp_path / "broken.py").write_text("def x(:\n  return", encoding="utf-8")
    with pytest.raises(ToolError, match="could not parse"):
        await ReadFunction(tmp_path).call(path="broken.py", name="x")
