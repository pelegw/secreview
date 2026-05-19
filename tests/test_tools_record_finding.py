"""Tests for the record_finding tool."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from secreview.models import Finding, Severity
from secreview.tools import RecordFinding
from secreview.tools.base import ToolError


async def test_records_and_hashes(fixture_repo: Path) -> None:
    sink: list[Finding] = []
    tool = RecordFinding(fixture_repo, sink)
    out = await tool.call(
        path="db.py",
        line_start=14,
        line_end=19,
        severity="high",
        kind="sql-injection",
        title="SQLi via f-string",
        description="user input concatenated into a SELECT.",
    )
    assert "recorded finding #1" in out
    assert len(sink) == 1

    f = sink[0]
    assert f.severity == Severity.HIGH
    assert f.kind == "sql-injection"
    assert f.line_start == 14
    assert f.line_end == 19

    # Hash should match what we'd compute from the actual file lines.
    expected_evidence = "\n".join(
        (fixture_repo / "db.py").read_text(encoding="utf-8").splitlines()[13:19]
    )
    expected_h = hashlib.sha256(expected_evidence.encode("utf-8")).hexdigest()
    assert f.evidence == expected_evidence
    assert f.evidence_sha256 == expected_h


async def test_rejects_inverted_range(fixture_repo: Path) -> None:
    tool = RecordFinding(fixture_repo, [])
    with pytest.raises(ToolError, match="line_start .* > line_end"):
        await tool.call(
            path="db.py",
            line_start=20,
            line_end=10,
            severity="low",
            kind="x",
            title="t",
            description="d",
        )


async def test_rejects_line_end_past_eof(fixture_repo: Path) -> None:
    tool = RecordFinding(fixture_repo, [])
    with pytest.raises(ToolError, match="past end of file"):
        await tool.call(
            path="config.py",
            line_start=1,
            line_end=9_999,
            severity="low",
            kind="x",
            title="t",
            description="d",
        )


async def test_rejects_missing_file(fixture_repo: Path) -> None:
    tool = RecordFinding(fixture_repo, [])
    with pytest.raises(ToolError, match="no such file"):
        await tool.call(
            path="ghost.py",
            line_start=1,
            line_end=1,
            severity="low",
            kind="x",
            title="t",
            description="d",
        )


async def test_rejects_bad_severity(fixture_repo: Path) -> None:
    tool = RecordFinding(fixture_repo, [])
    with pytest.raises(ToolError, match="unknown severity"):
        await tool.call(
            path="db.py",
            line_start=1,
            line_end=1,
            severity="catastrophic",
            kind="x",
            title="t",
            description="d",
        )


async def test_rejects_path_escape(isolated_repo: Path) -> None:
    tool = RecordFinding(isolated_repo, [])
    with pytest.raises(ToolError, match="escapes"):
        await tool.call(
            path="../secret.txt",
            line_start=1,
            line_end=1,
            severity="low",
            kind="x",
            title="t",
            description="d",
        )
