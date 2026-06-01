"""Smoke tests for run_multipass_review (per-file review pipeline)."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest

from secreview.models import Message, ProfileConfig, ToolCallRequest
from secreview.pipeline import (
    _dedupe_findings,
    _enumerate_in_scope_files,
    kept_findings,
    run_multipass_review,
)
from secreview.scope import Scope

_PROFILE = ProfileConfig(name="t", tool_call_style="native_json")


class ScriptedProvider:
    """Replays a scripted sequence of (text, tool_calls) tuples."""

    def __init__(self, responses: list[Message]) -> None:
        self._responses = list(responses)
        self.call_count = 0

    async def complete(self, **_: Any) -> Message:
        self.call_count += 1
        if not self._responses:
            raise AssertionError(
                f"ScriptedProvider exhausted at call #{self.call_count}"
            )
        return self._responses.pop(0)


def _text(t: str) -> Message:
    return Message(role="assistant", content=t)


def _call(name: str, args: dict, id_: str = "c1") -> Message:
    return Message(
        role="assistant",
        content=None,
        tool_calls=[ToolCallRequest(id=id_, name=name, arguments=args)],
    )


@pytest.fixture
def tmp_repo(tmp_path: Path, fixture_repo: Path) -> Path:
    dst = tmp_path / "repo"
    shutil.copytree(fixture_repo, dst)
    return dst


def test_enumerate_in_scope_files_sorted_smallest_first(fixture_repo: Path) -> None:
    """Smallest first: in training corpora and prod code, the canonical
    security-relevant files tend to be small/concentrated. We changed away
    from largest-first after the DVWA max_files=80 cap hid the smallest
    lab files."""
    scope = Scope.from_patterns(include=["**/*.py"])
    files = _enumerate_in_scope_files(fixture_repo, scope)
    assert all(f.endswith(".py") for f in files)
    assert all(not f.startswith("/") for f in files)
    sizes = [(fixture_repo / f).stat().st_size for f in files]
    assert sizes == sorted(sizes), (sizes, files)


def test_enumerate_respects_excludes(tmp_path: Path) -> None:
    (tmp_path / "keep.py").write_text("x", encoding="utf-8")
    (tmp_path / "vendor").mkdir()
    (tmp_path / "vendor" / "drop.py").write_text("x", encoding="utf-8")
    scope = Scope.from_patterns(include=["**/*.py"], exclude=["vendor/"])
    files = _enumerate_in_scope_files(tmp_path, scope)
    assert "keep.py" in files
    assert all("vendor" not in f for f in files)


def test_dedupe_findings_collapses_identical_ranges() -> None:
    from secreview.models import Finding, Severity

    f1 = Finding(
        path="a.py", line_start=1, line_end=5, evidence="x",
        evidence_sha256="0" * 64, severity=Severity.HIGH,
        kind="sqli", title="t", description="d",
    )
    f2 = f1.model_copy()
    f3 = f1.model_copy(update={"line_start": 6, "line_end": 10})
    out = _dedupe_findings([f1, f2, f3])
    assert len(out) == 2


async def test_multipass_iterates_files_and_collects_findings(
    tmp_repo: Path,
) -> None:
    """Two files in scope → reviewer runs twice. Findings from both accumulate."""
    # Use a tiny scoped repo: just config.py + db.py
    scope = Scope.from_patterns(include=["config.py", "db.py"])

    # Reviewer per file: one record_finding then done.
    provider = ScriptedProvider([
        # File 1 (db.py, larger so reviewed first)
        _call(
            "record_finding",
            {
                "path": "db.py",
                "line_start": 14,
                "line_end": 19,
                "severity": "high",
                "kind": "sql-injection",
                "title": "SQLi",
                "description": "...",
            },
        ),
        _text("done"),
        # File 2 (config.py)
        _call(
            "record_finding",
            {
                "path": "config.py",
                "line_start": 7,
                "line_end": 8,
                "severity": "medium",
                "kind": "hardcoded-secret",
                "title": "SECRET_KEY",
                "description": "...",
            },
        ),
        _text("done"),
        # Proofreader on finding #1
        _call("submit_verdict", {"verdict": "accept", "reason": "ok"}),
        # Proofreader on finding #2
        _call("submit_verdict", {"verdict": "accept", "reason": "ok"}),
    ])

    findings = await run_multipass_review(
        repo_root=tmp_repo,
        provider=provider,
        reviewer_model="r",
        reviewer_profile=_PROFILE,
        proofreader_model="p",
        proofreader_profile=_PROFILE,
        scope=scope,
    )
    assert len(findings) == 2
    kinds = {f.kind for f in findings}
    assert kinds == {"sql-injection", "hardcoded-secret"}
    assert all(f.proofread_verdict == "accept" for f in findings)
    assert len(kept_findings(findings)) == 2


async def test_multipass_max_files_cap(tmp_repo: Path) -> None:
    """max_files=1 → only the largest file gets reviewed."""
    scope = Scope.from_patterns(include=["**/*.py"])
    provider = ScriptedProvider([
        # Single reviewer pass (no findings) then done
        _text("nothing"),
    ])
    findings = await run_multipass_review(
        repo_root=tmp_repo,
        provider=provider,
        reviewer_model="r",
        reviewer_profile=_PROFILE,
        proofreader_model="p",
        proofreader_profile=_PROFILE,
        scope=scope,
        max_files=1,
    )
    assert findings == []
    # Exactly one reviewer pass should have occurred — confirmed by provider not
    # being exhausted partway through; if the cap leaked it would request more calls.
    assert provider.call_count == 1


async def test_multipass_section_timeout(tmp_repo: Path) -> None:
    """If a section's reviewer hangs past `section_timeout_s`, we skip it
    and move on without crashing."""
    import asyncio

    scope = Scope.from_patterns(include=["config.py"])

    class _HangingProvider:
        call_count = 0

        async def complete(self, **_):
            self.call_count += 1
            # Sleep longer than any plausible test runtime; wait_for should
            # cancel this.
            await asyncio.sleep(60)
            return _text("never returns")  # unreachable

    findings = await run_multipass_review(
        repo_root=tmp_repo,
        provider=_HangingProvider(),
        reviewer_model="r",
        reviewer_profile=_PROFILE,
        proofreader_model="p",
        proofreader_profile=_PROFILE,
        scope=scope,
        section_timeout_s=0.5,  # half a second — well under the sleep
    )
    assert findings == []  # nothing recorded; section was killed


async def test_multipass_enumerates_smallest_first(tmp_path: Path) -> None:
    """Regression test for the bug that hid the DVWA missed categories:
    files are now sorted smallest-first so 'capping at N files' doesn't
    silently drop the canonical small lab files."""
    (tmp_path / "big.py").write_text("x = 1\n" * 5000, encoding="utf-8")
    (tmp_path / "small.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "medium.py").write_text("x = 1\n" * 100, encoding="utf-8")
    from secreview.pipeline import _enumerate_in_scope_files

    files = _enumerate_in_scope_files(tmp_path, Scope.from_patterns(include=["**/*.py"]))
    assert files == ["small.py", "medium.py", "big.py"]


class TrivialProvider:
    """Returns 'no findings, done' on every call. Reentrant-safe — no shared
    state across concurrent calls — so it's a faithful stand-in for an
    inference server that handles many concurrent requests."""

    def __init__(self) -> None:
        self.call_count = 0

    async def complete(self, **_: Any) -> Message:
        # Atomic in asyncio (runs between await points)
        self.call_count += 1
        return Message(role="assistant", content="no findings, done")


async def test_multipass_concurrency_equivalent_to_serial(tmp_repo: Path) -> None:
    """With a reentrant provider, concurrency=4 produces the same number of
    findings as concurrency=1 (both should be 0 on a 'no findings, done'
    script). Also verifies the new code path doesn't error out — exercises
    the asyncio.gather + Semaphore wiring end to end."""
    scope = Scope.from_patterns(include=["**/*.py"])

    p1 = TrivialProvider()
    serial = await run_multipass_review(
        repo_root=tmp_repo,
        provider=p1,
        reviewer_model="r",
        reviewer_profile=_PROFILE,
        proofreader_model="p",
        proofreader_profile=_PROFILE,
        scope=scope,
        concurrency=1,
    )

    p4 = TrivialProvider()
    parallel = await run_multipass_review(
        repo_root=tmp_repo,
        provider=p4,
        reviewer_model="r",
        reviewer_profile=_PROFILE,
        proofreader_model="p",
        proofreader_profile=_PROFILE,
        scope=scope,
        concurrency=4,
    )

    assert len(serial) == len(parallel) == 0
    # The provider should have been called the same number of times in
    # both modes — concurrency changes scheduling, not workload.
    assert p1.call_count == p4.call_count


async def test_multipass_concurrency_with_findings(tmp_repo: Path) -> None:
    """Each in-scope file's reviewer emits exactly one finding, then we run
    the proofreader at concurrency=4. Verifies the per-section local sink
    correctly merges into the global sink under fanout, and that proofreader
    verdicts are written back onto the right Finding objects."""
    scope = Scope.from_patterns(include=["config.py", "db.py"])

    finding_for = {
        "config.py": {
            "path": "config.py", "line_start": 1, "line_end": 2,
            "severity": "low", "kind": "hardcoded-secret",
            "title": "secret", "description": "...",
        },
        "db.py": {
            "path": "db.py", "line_start": 14, "line_end": 19,
            "severity": "high", "kind": "sql-injection",
            "title": "sqli", "description": "...",
        },
    }

    class PerFileProvider:
        """Discriminates reviewer-vs-proofreader by which tools are in the
        kwargs (record_finding only exists in reviewer's toolbox,
        submit_verdict only in proofreader's). For reviewers, looks at the
        embedded file_path in the user prompt and emits the matching
        finding on first call, then 'done'. For proofreaders, returns
        accept. Order-independent — safe under concurrency."""

        def __init__(self) -> None:
            self._reviewer_call_counts: dict[str, int] = {}

        async def complete(self, **kwargs: Any) -> Message:
            tool_names = {t.name for t in kwargs["tools"]}
            if "submit_verdict" in tool_names:
                # Proofreader stage.
                return _call(
                    "submit_verdict",
                    {"verdict": "accept", "reason": "ok"},
                )
            # Reviewer stage: route by file_path string in the user msg.
            user = next(m for m in kwargs["messages"] if m.role == "user")
            text = user.content or ""
            for path in finding_for:
                if f"Path: {path}" in text:
                    n = self._reviewer_call_counts.get(path, 0)
                    self._reviewer_call_counts[path] = n + 1
                    if n == 0:
                        return _call("record_finding", finding_for[path])
                    return _text("done")
            # Out-of-scope file — just say done.
            return _text("done")

    findings = await run_multipass_review(
        repo_root=tmp_repo,
        provider=PerFileProvider(),
        reviewer_model="r",
        reviewer_profile=_PROFILE,
        proofreader_model="p",
        proofreader_profile=_PROFILE,
        scope=scope,
        concurrency=4,
    )
    assert len(findings) == 2
    assert sorted(f.path for f in findings) == ["config.py", "db.py"]
    assert all(f.proofread_verdict == "accept" for f in findings)


async def test_multipass_dedupes_same_finding_across_files(
    tmp_repo: Path,
) -> None:
    """If two file-passes record the same (path, lines) finding, only one
    survives dedup and only one proofreader call fires."""
    scope = Scope.from_patterns(include=["config.py", "db.py"])

    same_finding = {
        "path": "db.py",
        "line_start": 14,
        "line_end": 19,
        "severity": "high",
        "kind": "sql-injection",
        "title": "SQLi",
        "description": "...",
    }
    provider = ScriptedProvider([
        # File 1: record the finding
        _call("record_finding", same_finding),
        _text("done"),
        # File 2: also records the same finding
        _call("record_finding", same_finding),
        _text("done"),
        # Only ONE proofreader call should fire after dedup.
        _call("submit_verdict", {"verdict": "accept", "reason": "ok"}),
    ])
    findings = await run_multipass_review(
        repo_root=tmp_repo,
        provider=provider,
        reviewer_model="r",
        reviewer_profile=_PROFILE,
        proofreader_model="p",
        proofreader_profile=_PROFILE,
        scope=scope,
    )
    assert len(findings) == 1
    assert findings[0].proofread_verdict == "accept"
