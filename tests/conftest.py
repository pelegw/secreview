"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def fixture_repo() -> Path:
    """The committed docsapp/ fixture used everywhere a 'real' repo is needed."""
    return Path(__file__).parent / "fixtures" / "repo"


@pytest.fixture
def isolated_repo(tmp_path: Path) -> Path:
    """A small tmp 'repo' next to a 'secret outside' file. Used by path-escape tests."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "inside.py").write_text("x = 1\ny = 2\n", encoding="utf-8")
    # Sibling of the repo, NOT inside it. Anything that resolves here is an escape.
    (tmp_path / "secret.txt").write_text("PWNED", encoding="utf-8")
    return repo
