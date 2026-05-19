"""Path-safety unit tests, shared across every tool that takes a path."""

from __future__ import annotations

from pathlib import Path

import pytest

from secreview.tools.base import ToolError, safe_resolve


def test_resolves_inside_repo(isolated_repo: Path) -> None:
    p = safe_resolve(isolated_repo, "inside.py")
    assert p == (isolated_repo / "inside.py").resolve()


def test_rejects_dotdot_escape(isolated_repo: Path) -> None:
    with pytest.raises(ToolError, match="escapes repo root"):
        safe_resolve(isolated_repo, "../secret.txt")


def test_rejects_deep_dotdot_escape(isolated_repo: Path) -> None:
    with pytest.raises(ToolError, match="escapes repo root"):
        safe_resolve(isolated_repo, "../../../../../etc/passwd")


def test_rejects_absolute_path(isolated_repo: Path) -> None:
    with pytest.raises(ToolError, match="absolute paths not allowed"):
        safe_resolve(isolated_repo, "/etc/passwd")


def test_rejects_empty_path(isolated_repo: Path) -> None:
    with pytest.raises(ToolError, match="empty"):
        safe_resolve(isolated_repo, "")


def test_rejects_symlink_escape(tmp_path: Path) -> None:
    """If the repo has a symlink pointing outside, safe_resolve must catch it."""
    outside = tmp_path / "outside.txt"
    outside.write_text("X", encoding="utf-8")
    repo = tmp_path / "repo"
    repo.mkdir()
    link = repo / "tricky"
    link.symlink_to(outside)
    with pytest.raises(ToolError, match="escapes repo root"):
        safe_resolve(repo, "tricky")
