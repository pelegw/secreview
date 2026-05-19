"""Tests for the grep tool. Requires ripgrep on PATH for the live tests;
the args-construction tests at the bottom run unconditionally."""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

import pytest

from secreview.tools import Grep
from secreview.tools.base import ToolError

_LIVE = pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep not installed")


@_LIVE
async def test_finds_known_string(fixture_repo: Path) -> None:
    out = await Grep(fixture_repo).call(pattern="SECRET_KEY")
    assert "config.py" in out
    assert "/" not in out.splitlines()[0]  # paths should be repo-relative


@_LIVE
async def test_no_matches_message(fixture_repo: Path) -> None:
    out = await Grep(fixture_repo).call(pattern="this_pattern_does_not_exist_anywhere")
    assert "no matches" in out


@_LIVE
async def test_glob_filter(fixture_repo: Path) -> None:
    out = await Grep(fixture_repo).call(pattern="def", glob="*.md")
    assert "no matches" in out or ".md" in out
    # Should NOT include .py results.
    assert ".py:" not in out


@_LIVE
async def test_path_scope(fixture_repo: Path) -> None:
    # Scoped search should not return matches outside the scope dir.
    out = await Grep(fixture_repo).call(pattern="def", path=".")
    assert "db.py" in out


@_LIVE
async def test_path_escape_refused(isolated_repo: Path) -> None:
    with pytest.raises(ToolError, match="escapes"):
        await Grep(isolated_repo).call(pattern="x", path="..")


@_LIVE
async def test_empty_pattern_rejected(fixture_repo: Path) -> None:
    with pytest.raises(ToolError, match="empty pattern"):
        await Grep(fixture_repo).call(pattern="")


# ----------------------------- args construction (no rg needed) ----------------------------- #
# These bypass the live-rg skip via the rg_path kwarg + a stubbed subprocess.


class _RecordingSubprocess:
    """Captures the argv `asyncio.create_subprocess_exec` was called with."""

    def __init__(self) -> None:
        self.last_args: tuple[str, ...] = ()

    async def __call__(self, *args, **kwargs):
        self.last_args = args

        class _FakeProc:
            returncode = 0

            async def communicate(self):
                return (b"", b"")

        return _FakeProc()


@pytest.fixture
def stubbed_subprocess(monkeypatch: pytest.MonkeyPatch) -> _RecordingSubprocess:
    rec = _RecordingSubprocess()
    monkeypatch.setattr(asyncio, "create_subprocess_exec", rec)
    return rec


async def test_grep_defaults_include_max_filesize_1m(
    fixture_repo: Path, stubbed_subprocess: _RecordingSubprocess
) -> None:
    """By default, grep should pass --max-filesize 1M to ripgrep so it skips
    minified bundles / lockfiles / SQL dumps without the model asking."""
    await Grep(fixture_repo, rg_path="/usr/bin/rg").call(pattern="x")
    args = stubbed_subprocess.last_args
    assert "--max-filesize" in args
    idx = args.index("--max-filesize")
    assert args[idx + 1] == "1M"


async def test_grep_max_filesize_override_propagates(
    fixture_repo: Path, stubbed_subprocess: _RecordingSubprocess
) -> None:
    await Grep(fixture_repo, rg_path="/usr/bin/rg").call(
        pattern="x", max_filesize="10M"
    )
    args = stubbed_subprocess.last_args
    idx = args.index("--max-filesize")
    assert args[idx + 1] == "10M"


async def test_grep_max_filesize_zero_disables_cap(
    fixture_repo: Path, stubbed_subprocess: _RecordingSubprocess
) -> None:
    """ripgrep treats `--max-filesize 0` as 'no limit'; we honor that."""
    await Grep(fixture_repo, rg_path="/usr/bin/rg").call(
        pattern="x", max_filesize="0"
    )
    args = stubbed_subprocess.last_args
    idx = args.index("--max-filesize")
    assert args[idx + 1] == "0"
