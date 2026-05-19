"""Tests for the find_files tool."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from secreview.scope import Scope
from secreview.tools import FindFiles
from secreview.tools.base import ToolError

pytestmark = pytest.mark.skipif(
    shutil.which("rg") is None, reason="ripgrep not installed"
)


async def test_finds_files_by_glob(fixture_repo: Path) -> None:
    out = await FindFiles(fixture_repo).call(glob="**/*.py")
    assert "db.py" in out
    assert "auth.py" in out
    assert "config.py" in out
    # README.md must NOT appear.
    assert "README.md" not in out


async def test_glob_with_substring(tmp_path: Path) -> None:
    (tmp_path / "test_user.py").write_text("x", encoding="utf-8")
    (tmp_path / "test_admin.py").write_text("x", encoding="utf-8")
    (tmp_path / "production.py").write_text("x", encoding="utf-8")
    out = await FindFiles(tmp_path).call(glob="**/test_*.py")
    assert "test_user.py" in out
    assert "test_admin.py" in out
    assert "production.py" not in out


async def test_kind_filter(tmp_path: Path) -> None:
    """rg's --type narrows by language regardless of extension shape."""
    (tmp_path / "a.py").write_text("x", encoding="utf-8")
    (tmp_path / "b.js").write_text("x", encoding="utf-8")
    (tmp_path / "c.go").write_text("x", encoding="utf-8")
    out = await FindFiles(tmp_path).call(glob="**", kind="py")
    assert "a.py" in out
    assert "b.js" not in out
    assert "c.go" not in out


async def test_no_matches_reports_cleanly(fixture_repo: Path) -> None:
    out = await FindFiles(fixture_repo).call(glob="**/no_such_pattern.xyz")
    assert "no files matched" in out


async def test_empty_glob_rejected(fixture_repo: Path) -> None:
    with pytest.raises(ToolError, match="empty glob"):
        await FindFiles(fixture_repo).call(glob="")


async def test_unknown_type_surfaces_rg_error(tmp_path: Path) -> None:
    with pytest.raises(ToolError, match="ripgrep failed"):
        await FindFiles(tmp_path).call(glob="**", kind="this-is-not-a-real-type")


async def test_scope_excludes_propagated_to_rg(tmp_path: Path) -> None:
    (tmp_path / "in_scope.py").write_text("x", encoding="utf-8")
    (tmp_path / "vendor").mkdir()
    (tmp_path / "vendor" / "vendored.py").write_text("x", encoding="utf-8")
    scope = Scope.from_patterns(exclude=["vendor/"])
    out = await FindFiles(tmp_path, scope).call(glob="**/*.py")
    assert "in_scope.py" in out
    assert "vendor" not in out
    assert "vendored.py" not in out


async def test_path_scope_narrows_search(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x", encoding="utf-8")
    (tmp_path / "elsewhere.py").write_text("x", encoding="utf-8")
    out = await FindFiles(tmp_path).call(glob="**/*.py", path="src")
    assert "a.py" in out
    assert "elsewhere.py" not in out


async def test_path_escape_refused(isolated_repo: Path) -> None:
    with pytest.raises(ToolError, match="escapes"):
        await FindFiles(isolated_repo).call(glob="**", path="..")


async def test_repo_relative_paths_returned(fixture_repo: Path) -> None:
    out = await FindFiles(fixture_repo).call(glob="**/*.py")
    # No absolute paths in the output (the repo root prefix was stripped).
    for line in out.splitlines():
        if line.startswith("..."):
            continue
        assert not line.startswith("/"), line
