"""Tests for the list_dir tool."""

from __future__ import annotations

from pathlib import Path

import pytest

from secreview.tools import ListDir
from secreview.tools.base import ToolError


async def test_lists_repo_root(fixture_repo: Path) -> None:
    out = await ListDir(fixture_repo).call(path=".")
    assert "db.py" in out
    assert "config.py" in out
    assert "README.md" in out


async def test_skips_hidden_and_noise(tmp_path: Path) -> None:
    (tmp_path / ".hidden").write_text("x", encoding="utf-8")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "real.py").write_text("x", encoding="utf-8")
    out = await ListDir(tmp_path).call(path=".")
    assert "real.py" in out
    assert ".hidden" not in out
    assert "__pycache__" not in out


async def test_empty_path_is_root(fixture_repo: Path) -> None:
    out = await ListDir(fixture_repo).call(path="")
    assert "db.py" in out


async def test_missing_dir_raises(fixture_repo: Path) -> None:
    with pytest.raises(ToolError, match="no such"):
        await ListDir(fixture_repo).call(path="not-there")


async def test_file_rejected(fixture_repo: Path) -> None:
    with pytest.raises(ToolError, match="not a directory"):
        await ListDir(fixture_repo).call(path="db.py")


async def test_path_escape_refused(isolated_repo: Path) -> None:
    with pytest.raises(ToolError, match="escapes"):
        await ListDir(isolated_repo).call(path="..")


# ----------------------------- big-repo helpers ----------------------------- #


async def test_files_show_sizes(tmp_path: Path) -> None:
    (tmp_path / "small.txt").write_text("hi\n", encoding="utf-8")
    (tmp_path / "medium.txt").write_text("x" * 5000, encoding="utf-8")
    out = await ListDir(tmp_path).call(path=".")
    # Small file shows in bytes; medium in KB.
    assert "small.txt" in out and "B" in out
    assert "medium.txt" in out and "KB" in out


async def test_dirs_show_entry_counts(tmp_path: Path) -> None:
    sub = tmp_path / "src"
    sub.mkdir()
    for i in range(7):
        (sub / f"f{i}.py").write_text("x", encoding="utf-8")
    (tmp_path / "empty").mkdir()
    out = await ListDir(tmp_path).call(path=".")
    assert "src/" in out
    assert "7 entries" in out
    assert "empty/" in out
    assert "0 entries" in out


async def test_depth_2_produces_tree_slice(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x", encoding="utf-8")
    (tmp_path / "src" / "sub").mkdir()
    (tmp_path / "src" / "sub" / "b.py").write_text("x", encoding="utf-8")
    out = await ListDir(tmp_path).call(path=".", depth=2)
    assert "src/" in out
    assert "a.py" in out
    # depth=2 includes src/ AND its children — but NOT src/sub's children.
    assert "sub/" in out
    assert "b.py" not in out
    # And indentation differentiates levels (two-space prefix for depth 2).
    assert "  a.py" in out


async def test_depth_3_descends_further(tmp_path: Path) -> None:
    (tmp_path / "src" / "sub").mkdir(parents=True)
    (tmp_path / "src" / "sub" / "b.py").write_text("x", encoding="utf-8")
    out = await ListDir(tmp_path).call(path=".", depth=3)
    assert "b.py" in out


async def test_depth_capped_at_max(tmp_path: Path) -> None:
    """Pass depth=99; result should not exceed the internal max (3)."""
    p = tmp_path / "a" / "b" / "c" / "d" / "e"
    p.mkdir(parents=True)
    (p / "deep.py").write_text("x", encoding="utf-8")
    out = await ListDir(tmp_path).call(path=".", depth=99)
    # Level 4+ should not be reached. `deep.py` lives at depth 5 from root.
    assert "deep.py" not in out
    # But the chain up to depth 3 IS visible.
    assert "a/" in out
    assert "b/" in out
    assert "c/" in out
    assert "d/" not in out


async def test_default_depth_is_one(tmp_path: Path) -> None:
    """Without an explicit depth, recursion stays at the immediate level."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x", encoding="utf-8")
    out = await ListDir(tmp_path).call(path=".")
    assert "src/" in out
    assert "a.py" not in out


async def test_dir_visible_when_include_is_file_shaped(tmp_path: Path) -> None:
    """Regression test: a scope like `include=['**/*.js']` should still
    show the `app/` directory in list_dir output even though `app/` itself
    doesn't match the .js glob. Without this, the model would conclude
    the repo has only the .js files at the top level."""
    from secreview.scope import Scope

    (tmp_path / "top.js").write_text("x", encoding="utf-8")
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "inner.js").write_text("x", encoding="utf-8")
    scope = Scope.from_patterns(include=["**/*.js"])
    out = await ListDir(tmp_path, scope).call(path=".", depth=2)
    assert "top.js" in out
    assert "app/" in out, f"app/ directory should be navigable; got: {out!r}"
    assert "inner.js" in out  # because depth=2 reaches into app/


async def test_entry_count_excludes_dotfiles_and_skip_dirs(tmp_path: Path) -> None:
    sub = tmp_path / "src"
    sub.mkdir()
    (sub / "real.py").write_text("x", encoding="utf-8")
    (sub / ".hidden").write_text("x", encoding="utf-8")
    (sub / "__pycache__").mkdir()
    out = await ListDir(tmp_path).call(path=".")
    # Only real.py counts.
    assert "1 entries" in out
