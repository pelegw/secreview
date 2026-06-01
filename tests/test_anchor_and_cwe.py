"""Tests for anchor-based line derivation (record_finding) and CWE
classification (cwe module + the record_finding/submit_verdict integration)."""

from __future__ import annotations

from pathlib import Path

import pytest

from secreview.anchor import AnchorNotFound, locate_anchor
from secreview.cwe import (
    NONE_CWE,
    apply_severity_ceiling,
    cwe_family,
    cwe_name,
    is_known_cwe,
    resolve_label,
)
from secreview.models import Severity
from secreview.tools import RecordFinding
from secreview.tools.base import ToolError


# --------------------------------- anchor --------------------------------- #


def test_locate_anchor_exact_single() -> None:
    lines = ["def f():", "    x = eval(user_input)", "    return x"]
    assert locate_anchor(lines, "x = eval(user_input)") == (2, 2)


def test_locate_anchor_multiline() -> None:
    lines = ["a = 1", "if user:", "    run(user)", "b = 2"]
    assert locate_anchor(lines, "if user:\n    run(user)") == (2, 3)


def test_locate_anchor_normalized_indentation() -> None:
    # quoted with different leading whitespace than the file
    lines = ["class C:", "        secret = 'abc123'", "        return"]
    assert locate_anchor(lines, "secret = 'abc123'") == (2, 2)


def test_locate_anchor_disambiguates_with_hint() -> None:
    lines = ["x = 1", "y = 2", "x = 1", "z = 3", "x = 1"]
    assert locate_anchor(lines, "x = 1", line_hint=3) == (3, 3)
    assert locate_anchor(lines, "x = 1", line_hint=5) == (5, 5)


def test_locate_anchor_not_found_raises() -> None:
    with pytest.raises(AnchorNotFound):
        locate_anchor(["a = 1"], "totally not here")


# ---------------------------------- cwe ----------------------------------- #


@pytest.mark.parametrize(
    "label,cwe",
    [
        ("sql-injection", "CWE-89"),
        ("broken-authz", "CWE-862"),
        ("missing-rate-limit", "CWE-799"),
        ("ssti", "CWE-1336"),
        ("prototype-pollution", "CWE-1321"),
        ("reverse-tabnapping", "CWE-1022"),  # typo variant
        ("CWE-79", "CWE-79"),               # raw id passthrough
    ],
)
def test_resolve_label(label: str, cwe: str) -> None:
    assert resolve_label(label) == cwe


def test_resolve_label_unknown_is_none_not_shoehorned() -> None:
    assert resolve_label("some-novel-weakness-we-dont-map") == NONE_CWE
    assert resolve_label("CWE-99999") == NONE_CWE  # nonexistent id


def test_family_and_name() -> None:
    assert cwe_family("CWE-89") == "CWE-137"
    assert cwe_family("CWE-137") == "CWE-137"          # family maps to itself
    assert cwe_family(NONE_CWE) == "uncategorized"
    assert "SQL" in cwe_name("CWE-89")
    assert cwe_name(NONE_CWE) == "Uncategorized"


def test_ceiling_bounded_vs_context_dependent() -> None:
    # bounded class capped
    assert apply_severity_ceiling("CWE-693", Severity.HIGH) == Severity.LOW   # sec header
    assert apply_severity_ceiling("CWE-328", Severity.CRITICAL) == Severity.MEDIUM  # weak hash
    # context-dependent class uncapped
    assert apply_severity_ceiling("CWE-89", Severity.CRITICAL) == Severity.CRITICAL
    assert apply_severity_ceiling("CWE-79", Severity.CRITICAL) == Severity.CRITICAL
    # family id has no ceiling
    assert apply_severity_ceiling("CWE-137", Severity.CRITICAL) == Severity.CRITICAL


def test_every_catalog_family_is_declared() -> None:
    from secreview.cwe import CWE_CATALOG, FAMILIES
    for _id, (_name, fam, _ceil) in CWE_CATALOG.items():
        assert fam in FAMILIES


def test_is_known_cwe() -> None:
    assert is_known_cwe("CWE-89")
    assert is_known_cwe("CWE-137")  # family
    assert is_known_cwe(NONE_CWE)
    assert not is_known_cwe("CWE-99999")


# ----------------------- record_finding integration ----------------------- #


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "app.py").write_text(
        "def login(req):\n"
        "    q = \"SELECT * FROM u WHERE n='\" + req.name + \"'\"\n"
        "    return db.execute(q)\n",
        encoding="utf-8",
    )
    return tmp_path


async def test_record_finding_derives_lines_from_anchor(repo: Path) -> None:
    sink: list = []
    tool = RecordFinding(repo, sink)
    msg = await tool.call(
        path="app.py",
        anchor='q = "SELECT * FROM u WHERE n=\'" + req.name + "\'"',
        cwe="CWE-89",
        severity="high",
        title="SQLi",
        description="user input concatenated into query",
    )
    [f] = sink
    assert (f.line_start, f.line_end) == (2, 2)  # DERIVED, not typed
    assert f.cwe == "CWE-89"
    assert f.cwe_family == "CWE-137"
    assert "SQL" in f.kind
    assert "recorded" in msg


async def test_record_finding_bad_anchor_rejected(repo: Path) -> None:
    tool = RecordFinding(repo, [])
    with pytest.raises(ToolError):
        await tool.call(
            path="app.py", anchor="this code is not in the file",
            cwe="CWE-89", severity="high", title="t", description="d",
        )


async def test_record_finding_unknown_cwe_rejected(repo: Path) -> None:
    tool = RecordFinding(repo, [])
    with pytest.raises(ToolError):
        await tool.call(
            path="app.py", anchor="return db.execute(q)",
            cwe="CWE-99999", severity="low", title="t", description="d",
        )


def test_apply_verdict_relocates_via_corrected_anchor(tmp_path: Path) -> None:
    """corrected_anchor moves the finding to the right line and refreshes evidence."""
    import hashlib
    from secreview.models import Finding, VerdictWrite
    from secreview.pipeline import _apply_verdict

    (tmp_path / "v.py").write_text(
        "def view(req):\n    safe = escape(req.x)\n    sink = eval(req.x)\n",
        encoding="utf-8",
    )
    f = Finding(
        path="v.py", line_start=2, line_end=2, evidence="    safe = escape(req.x)",
        evidence_sha256=hashlib.sha256(b"    safe = escape(req.x)").hexdigest(),
        severity=Severity.HIGH, kind="Code Injection", cwe="CWE-94",
        cwe_family="CWE-137", title="t", description="d",
    )
    v = VerdictWrite(verdict="accept", reason="real sink is the eval line",
                     corrected_anchor="sink = eval(req.x)")
    _apply_verdict(tmp_path, f, v)
    assert (f.line_start, f.line_end) == (3, 3)
    assert "eval(req.x)" in f.evidence


def test_apply_verdict_relocates_cross_file(tmp_path: Path) -> None:
    """corrected_path moves the finding from a display template to the live file."""
    import hashlib
    from secreview.models import Finding, VerdictWrite
    from secreview.pipeline import _apply_verdict

    (tmp_path / "tpl.html").write_text("<code>url = request.POST['u']</code>\n", encoding="utf-8")
    (tmp_path / "views.py").write_text(
        "def go(req):\n    url = request.POST['u']\n    return fetch(url)\n", encoding="utf-8",
    )
    f = Finding(
        path="tpl.html", line_start=1, line_end=1,
        evidence="<code>url = request.POST['u']</code>",
        evidence_sha256=hashlib.sha256(b"<code>url = request.POST['u']</code>").hexdigest(),
        severity=Severity.HIGH, kind="SSRF", cwe="CWE-918", cwe_family="CWE-137",
        title="t", description="d",
    )
    v = VerdictWrite(verdict="accept", reason="real sink is in views.py not the template",
                     corrected_anchor="url = request.POST['u']", corrected_path="views.py")
    _apply_verdict(tmp_path, f, v)
    assert f.path == "views.py"
    assert (f.line_start, f.line_end) == (2, 2)


async def test_record_finding_legacy_lines_still_work(repo: Path) -> None:
    """Recorded-transcript path: explicit lines + free-form kind, resolved to CWE."""
    sink: list = []
    tool = RecordFinding(repo, sink)
    await tool.call(
        path="app.py", line_start=2, line_end=2,
        kind="sql-injection", severity="high", title="t", description="d",
    )
    [f] = sink
    assert (f.line_start, f.line_end) == (2, 2)
    assert f.cwe == "CWE-89"        # resolved from legacy kind
    assert f.kind == "sql-injection"  # display label preserved
