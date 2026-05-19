"""Per-tool scope-enforcement tests.

Every path-taking tool must refuse out-of-scope paths. list_dir must filter
excluded children out of its output entirely (the model should not even
learn the names of excluded subdirs).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from secreview.models import Finding
from secreview.scope import Scope
from secreview.tools import (
    FindCallers,
    Grep,
    ListDir,
    ReadFile,
    ReadFunction,
    RecordFinding,
)
from secreview.tools.base import ToolError

# Used by every tool test: exclude `db.py` from scope. The fixture has a
# planted SQLi vuln in db.py, so we can verify scope blocks even on a
# file that looks "interesting" to the model.
_EXCLUDE_DB = Scope.from_patterns(exclude=["db.py"])


async def test_read_file_refuses_out_of_scope(fixture_repo: Path) -> None:
    with pytest.raises(ToolError, match="out of configured scope"):
        await ReadFile(fixture_repo, _EXCLUDE_DB).call(path="db.py")


async def test_read_file_still_allows_in_scope(fixture_repo: Path) -> None:
    out = await ReadFile(fixture_repo, _EXCLUDE_DB).call(path="config.py")
    assert "SECRET_KEY" in out


async def test_read_function_refuses_out_of_scope(fixture_repo: Path) -> None:
    with pytest.raises(ToolError, match="out of configured scope"):
        await ReadFunction(fixture_repo, _EXCLUDE_DB).call(
            path="db.py", name="get_user_by_name"
        )


async def test_list_dir_hides_out_of_scope_children(tmp_path: Path) -> None:
    """An excluded child must not appear in list_dir output at all — the
    model should not even know it exists."""
    (tmp_path / "secret_dir").mkdir()
    (tmp_path / "secret_dir" / "thing.py").write_text("x", encoding="utf-8")
    (tmp_path / "public.py").write_text("x", encoding="utf-8")
    scope = Scope.from_patterns(exclude=["secret_dir/"])
    out = await ListDir(tmp_path, scope).call(path=".")
    assert "public.py" in out
    assert "secret_dir" not in out


async def test_list_dir_hides_excluded_files(tmp_path: Path) -> None:
    (tmp_path / "keep.py").write_text("x", encoding="utf-8")
    (tmp_path / "drop.py").write_text("x", encoding="utf-8")
    scope = Scope.from_patterns(exclude=["drop.py"])
    out = await ListDir(tmp_path, scope).call(path=".")
    assert "keep.py" in out
    assert "drop.py" not in out


async def test_record_finding_refuses_out_of_scope(fixture_repo: Path) -> None:
    sink: list[Finding] = []
    tool = RecordFinding(fixture_repo, sink, _EXCLUDE_DB)
    with pytest.raises(ToolError, match="out of configured scope"):
        await tool.call(
            path="db.py",
            line_start=14,
            line_end=19,
            severity="high",
            kind="sql-injection",
            title="t",
            description="d",
        )
    assert sink == []


@pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep not installed")
async def test_grep_respects_scope_via_rg_globs(tmp_path: Path) -> None:
    (tmp_path / "in_scope.py").write_text("SECRET_KEY = 1\n", encoding="utf-8")
    (tmp_path / "vendor").mkdir()
    (tmp_path / "vendor" / "out.py").write_text("SECRET_KEY = 2\n", encoding="utf-8")
    scope = Scope.from_patterns(exclude=["vendor/"])
    out = await Grep(tmp_path, scope).call(pattern="SECRET_KEY")
    assert "in_scope.py" in out
    assert "vendor/" not in out
    assert "out.py" not in out


@pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep not installed")
async def test_find_callers_respects_scope(tmp_path: Path) -> None:
    (tmp_path / "in_scope.py").write_text("doit()\n", encoding="utf-8")
    (tmp_path / "vendor").mkdir()
    (tmp_path / "vendor" / "out.py").write_text("doit()\n", encoding="utf-8")
    scope = Scope.from_patterns(exclude=["vendor/"])
    out = await FindCallers(tmp_path, scope).call(symbol="doit")
    assert "in_scope.py" in out
    assert "vendor" not in out


async def test_default_scope_is_everything(fixture_repo: Path) -> None:
    """Smoke check: with no scope passed, every tool behaves as before."""
    # Each constructor must work without a scope kwarg (default = all).
    assert ReadFile(fixture_repo).scope.include_patterns == ("**",)
    assert ReadFunction(fixture_repo).scope.include_patterns == ("**",)
    assert ListDir(fixture_repo).scope.include_patterns == ("**",)
    assert RecordFinding(fixture_repo, []).scope.include_patterns == ("**",)
    assert Grep(fixture_repo).scope.include_patterns == ("**",)
    assert FindCallers(fixture_repo).scope.include_patterns == ("**",)
