"""SARIF emission tests.

The headline test validates against the official SARIF 2.1.0 JSON Schema
(committed at tests/fixtures/sarif-2.1.0-schema.json). Smaller tests check
structural concerns the schema can't express well: severity mapping,
rule deduplication, proofreader trace plumbing.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from jsonschema import Draft4Validator

from secreview.findings import emit_sarif
from secreview.models import Finding, Severity

_SCHEMA_PATH = Path(__file__).parent / "fixtures" / "sarif-2.1.0-schema.json"


@pytest.fixture(scope="module")
def sarif_validator() -> Draft4Validator:
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    return Draft4Validator(schema)


def _mk_finding(
    *,
    path: str = "db.py",
    kind: str = "sql-injection",
    severity: Severity = Severity.HIGH,
    evidence: str = "def x(): pass",
    proofread_verdict: str | None = None,
    proofread_reason: str | None = None,
) -> Finding:
    return Finding(
        path=path,
        line_start=14,
        line_end=19,
        evidence=evidence,
        evidence_sha256=hashlib.sha256(evidence.encode("utf-8")).hexdigest(),
        severity=severity,
        kind=kind,
        title=f"{kind} finding",
        description="...",
        proofread_verdict=proofread_verdict,  # type: ignore[arg-type]
        proofread_reason=proofread_reason,
    )


def test_empty_findings_validates(sarif_validator: Draft4Validator) -> None:
    sarif_validator.validate(emit_sarif([]))


def test_single_finding_validates(sarif_validator: Draft4Validator) -> None:
    sarif_validator.validate(emit_sarif([_mk_finding()]))


def test_multiple_findings_validate(sarif_validator: Draft4Validator) -> None:
    sarif_validator.validate(
        emit_sarif(
            [
                _mk_finding(kind="sql-injection", severity=Severity.HIGH),
                _mk_finding(kind="command-injection", severity=Severity.CRITICAL),
                _mk_finding(kind="hardcoded-secret", severity=Severity.MEDIUM),
                _mk_finding(kind="path-traversal", severity=Severity.HIGH),
                _mk_finding(kind="broken-authz", severity=Severity.HIGH),
            ]
        )
    )


def test_severity_mapping() -> None:
    out = emit_sarif(
        [
            _mk_finding(severity=Severity.LOW, kind="a"),
            _mk_finding(severity=Severity.MEDIUM, kind="b"),
            _mk_finding(severity=Severity.HIGH, kind="c"),
            _mk_finding(severity=Severity.CRITICAL, kind="d"),
        ]
    )
    results = out["runs"][0]["results"]
    assert [r["level"] for r in results] == ["note", "warning", "error", "error"]
    # Properties carry the original severity so downstream tools can recover it.
    assert [r["properties"]["severity"] for r in results] == [
        "low",
        "medium",
        "high",
        "critical",
    ]


def test_rule_dedup() -> None:
    """Two findings of the same kind should produce ONE rule entry referenced twice."""
    out = emit_sarif(
        [_mk_finding(kind="sql-injection"), _mk_finding(kind="sql-injection")]
    )
    rules = out["runs"][0]["tool"]["driver"]["rules"]
    assert len(rules) == 1
    results = out["runs"][0]["results"]
    assert [r["ruleIndex"] for r in results] == [0, 0]


def test_proofreader_trace_surfaces() -> None:
    out = emit_sarif(
        [
            _mk_finding(
                proofread_verdict="accept",
                proofread_reason="lines 14-19 confirm SQLi",
            )
        ]
    )
    props = out["runs"][0]["results"][0]["properties"]
    assert props["proofreadVerdict"] == "accept"
    assert "SQLi" in props["proofreadReason"]


def test_evidence_in_snippet() -> None:
    out = emit_sarif([_mk_finding(evidence="cur.execute(f\"...{user}\")")])
    region = out["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["region"]
    assert region["startLine"] == 14
    assert region["endLine"] == 19
    assert "execute" in region["snippet"]["text"]


def test_artifact_uri_is_repo_relative() -> None:
    """Critical for IDE integrations: paths must be repo-relative URIs, not absolute."""
    out = emit_sarif([_mk_finding(path="src/secreview/cli.py")])
    uri = out["runs"][0]["results"][0]["locations"][0]["physicalLocation"][
        "artifactLocation"
    ]["uri"]
    assert uri == "src/secreview/cli.py"
    assert not uri.startswith("/")


def test_full_round_trip_round_trips_via_json() -> None:
    """The emitted dict must be JSON-serializable as-is (no enums, no Paths)."""
    doc = emit_sarif([_mk_finding()])
    s = json.dumps(doc)
    parsed = json.loads(s)
    assert parsed == doc
