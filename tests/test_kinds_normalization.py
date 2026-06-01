"""Tests for kind canonicalization, severity ceilings, and their application in
`kept_findings` — the deterministic backstops for the metadata defects (kind
mislabels, hardening-class severity inflation) that drove the FP8 PARTIAL rate."""

from __future__ import annotations

import hashlib

import pytest

from secreview.kinds import (
    CANONICAL_KINDS,
    HARD_SEVERITY_CEILING,
    apply_severity_ceiling,
    canonical_kind,
)
from secreview.models import Finding, Severity
from secreview.pipeline import kept_findings


def _finding(**over: object) -> Finding:
    base = dict(
        path="app.py",
        line_start=10,
        line_end=12,
        evidence="x = 1",
        evidence_sha256=hashlib.sha256(b"x = 1").hexdigest(),
        severity=Severity.HIGH,
        kind="xss",
        title="t",
        description="d",
        proofread_verdict="accept",
    )
    base.update(over)
    return Finding(**base)  # type: ignore[arg-type]


# ------------------------------ kinds module ------------------------------ #


@pytest.mark.parametrize(
    "alias,canon",
    [
        ("broken-authz", "broken-access-control"),
        ("missing-input-validation", "input-validation"),
        ("weak-crypto", "weak-cryptography"),
        ("missing-csrf", "csrf"),
        ("reflected-xss", "xss"),
        ("rate-limiting", "missing-rate-limit"),
        ("info-disclosure", "information-disclosure"),
    ],
)
def test_canonical_kind_maps_aliases(alias: str, canon: str) -> None:
    assert canonical_kind(alias) == canon
    assert canon in CANONICAL_KINDS


def test_canonical_kind_passthrough_for_known_and_unknown() -> None:
    assert canonical_kind("sql-injection") == "sql-injection"  # already canonical
    assert canonical_kind("BROKEN-AUTHZ") == "broken-access-control"  # case-insensitive
    assert canonical_kind("some-novel-kind") == "some-novel-kind"  # never dropped


def test_ceiling_caps_only_bounded_classes() -> None:
    # bounded classes are capped...
    assert apply_severity_ceiling("missing-security-header", Severity.HIGH) == Severity.LOW
    assert apply_severity_ceiling("weak-hash", Severity.CRITICAL) == Severity.MEDIUM
    # ...via alias too
    assert apply_severity_ceiling("tabnabbing", Severity.HIGH) == Severity.LOW
    # context-dependent classes are NOT capped
    assert apply_severity_ceiling("xss", Severity.CRITICAL) == Severity.CRITICAL
    assert apply_severity_ceiling("sql-injection", Severity.CRITICAL) == Severity.CRITICAL
    # never raises a severity that's already below the ceiling
    assert apply_severity_ceiling("missing-security-header", Severity.LOW) == Severity.LOW


def test_every_ceiling_key_is_canonical() -> None:
    for k in HARD_SEVERITY_CEILING:
        assert k in CANONICAL_KINDS


# --------------------------- kept_findings apply --------------------------- #


def test_kept_applies_corrected_kind_and_canonicalizes() -> None:
    f = _finding(kind="broken-authz", proofread_corrected_kind="missing-rate-limit",
                 severity=Severity.MEDIUM)
    [k] = kept_findings([f])
    assert k.kind == "missing-rate-limit"
    # missing-rate-limit has a medium ceiling, so medium stays
    assert k.severity == Severity.MEDIUM


def test_kept_canonicalizes_kind_without_relabel() -> None:
    f = _finding(kind="broken-authz")  # alias, no explicit correction
    [k] = kept_findings([f])
    assert k.kind == "broken-access-control"


def test_kept_applies_severity_ceiling_for_hardening_class() -> None:
    f = _finding(kind="missing-security-header", severity=Severity.HIGH)
    [k] = kept_findings([f])
    assert k.kind == "missing-security-header"
    assert k.severity == Severity.LOW  # capped


def test_kept_ceiling_uses_corrected_kind() -> None:
    # reviewer said xss/high; proofreader relabels to missing-security-header.
    # The ceiling must key off the CORRECTED kind, not the original.
    f = _finding(kind="xss", severity=Severity.HIGH,
                 proofread_corrected_kind="missing-security-header")
    [k] = kept_findings([f])
    assert k.kind == "missing-security-header"
    assert k.severity == Severity.LOW


def test_kept_downgrade_then_ceiling_compose() -> None:
    # downgrade to high, kind relabel to weak-hash whose ceiling is medium ->
    # final severity is medium (the tighter of the two).
    f = _finding(kind="weak-cryptography", severity=Severity.CRITICAL,
                 proofread_verdict="downgrade", proofread_downgraded_to=Severity.HIGH,
                 proofread_corrected_kind="weak-hash")
    [k] = kept_findings([f])
    assert k.kind == "weak-hash"
    assert k.severity == Severity.MEDIUM


def test_kept_context_class_severity_preserved() -> None:
    f = _finding(kind="sql-injection", severity=Severity.CRITICAL)
    [k] = kept_findings([f])
    assert k.severity == Severity.CRITICAL  # not capped


# ------------------------- duplicate flagging ------------------------- #


def test_overlapping_same_cwe_flagged_as_possible_duplicate() -> None:
    a = _finding(path="ping.cpp", line_start=12, line_end=16, cwe="CWE-78")
    b = _finding(path="ping.cpp", line_start=14, line_end=16, cwe="CWE-78")
    out = kept_findings([a, b])
    assert out[0].possible_duplicate_of == ["ping.cpp:14-16"]
    assert out[1].possible_duplicate_of == ["ping.cpp:12-16"]


def test_no_flag_for_different_cwe_even_if_overlapping() -> None:
    a = _finding(path="x.py", line_start=10, line_end=20, cwe="CWE-89")
    b = _finding(path="x.py", line_start=12, line_end=15, cwe="CWE-79")
    out = kept_findings([a, b])
    assert all(not f.possible_duplicate_of for f in out)


def test_no_flag_for_same_cwe_non_overlapping() -> None:
    a = _finding(path="x.py", line_start=10, line_end=15, cwe="CWE-94")
    b = _finding(path="x.py", line_start=40, line_end=45, cwe="CWE-94")
    out = kept_findings([a, b])
    assert all(not f.possible_duplicate_of for f in out)


def test_no_flag_across_different_files() -> None:
    a = _finding(path="a.py", line_start=10, line_end=15, cwe="CWE-94")
    b = _finding(path="b.py", line_start=10, line_end=15, cwe="CWE-94")
    out = kept_findings([a, b])
    assert all(not f.possible_duplicate_of for f in out)


# --------------------- informational severity tier --------------------- #


def test_informational_is_below_low() -> None:
    assert not Severity.INFORMATIONAL.at_least(Severity.LOW)
    assert Severity.LOW.at_least(Severity.INFORMATIONAL)
    assert Severity.INFORMATIONAL.at_least(Severity.INFORMATIONAL)


def test_kept_downgrade_to_informational() -> None:
    # a real CWE-78 pattern in dead code, proofreader downgraded to informational
    f = _finding(
        kind="OS Command Injection", cwe="CWE-78", severity=Severity.CRITICAL,
        proofread_verdict="downgrade", proofread_downgraded_to=Severity.INFORMATIONAL,
    )
    [k] = kept_findings([f])
    assert k.severity == Severity.INFORMATIONAL  # not capped/altered by the ceiling


def test_informational_maps_to_sarif_none() -> None:
    from secreview.findings.sarif import emit_sarif
    f = _finding(cwe="CWE-78", severity=Severity.INFORMATIONAL)
    doc = emit_sarif([f])
    assert doc["runs"][0]["results"][0]["level"] == "none"
