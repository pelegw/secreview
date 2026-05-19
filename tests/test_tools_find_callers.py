"""Tests for the find_callers tool."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from secreview.tools import FindCallers
from secreview.tools.base import ToolError

pytestmark = pytest.mark.skipif(
    shutil.which("rg") is None, reason="ripgrep not installed"
)


async def test_finds_callsite(fixture_repo: Path) -> None:
    out = await FindCallers(fixture_repo).call(symbol="get_user_by_name")
    # app.py calls it; db.py defines it (also matches `def get_user_by_name(`).
    assert "app.py" in out
    assert "db.py" in out


async def test_rejects_parens_in_symbol(fixture_repo: Path) -> None:
    with pytest.raises(ToolError, match="invalid symbol"):
        await FindCallers(fixture_repo).call(symbol="foo()")


async def test_rejects_dotted_symbol(fixture_repo: Path) -> None:
    with pytest.raises(ToolError, match="invalid symbol"):
        await FindCallers(fixture_repo).call(symbol="Foo.bar")


async def test_rejects_regex_meta(fixture_repo: Path) -> None:
    with pytest.raises(ToolError, match="invalid symbol"):
        await FindCallers(fixture_repo).call(symbol=".*")
