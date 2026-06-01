"""SARIF 2.1.0 emission.

Maps our `Finding` model onto the SARIF result schema. Output validates
against the official SARIF 2.1.0 JSON Schema (draft-04) via jsonschema; the
test for this lives at tests/test_sarif_schema.py.
"""

from __future__ import annotations

from typing import Any

from .. import __version__
from ..cwe import FAMILIES, cwe_name
from ..models import Finding, Severity

# Severity → SARIF `level`. SARIF distinguishes only four levels; we collapse
# critical and high together into "error" but preserve the actual severity in
# `properties.severity` for tools that want it back. `informational` maps to
# "none" — SARIF's level for a result that isn't a problem in the current code.
_LEVEL_FOR: dict[Severity, str] = {
    Severity.CRITICAL: "error",
    Severity.HIGH: "error",
    Severity.MEDIUM: "warning",
    Severity.LOW: "note",
    Severity.INFORMATIONAL: "none",
}


def emit_sarif(findings: list[Finding]) -> dict[str, Any]:
    """Render `findings` as a SARIF 2.1.0 document (a Python dict; caller serializes)."""
    rule_index: dict[str, int] = {}
    rules: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []

    for f in findings:
        # Prefer the CWE id as the rule key; fall back to the free-form kind.
        rule_id = f.cwe if (f.cwe and f.cwe != "CWE-NONE") else f.kind
        rule_name = cwe_name(f.cwe) if (f.cwe and f.cwe != "CWE-NONE") else f.kind
        idx = rule_index.get(rule_id)
        if idx is None:
            idx = len(rules)
            rule_index[rule_id] = idx
            rules.append(
                {
                    "id": rule_id,
                    "name": rule_name,
                    "shortDescription": {"text": rule_name},
                    "defaultConfiguration": {"level": _LEVEL_FOR[f.severity]},
                }
            )

        props: dict[str, Any] = {
            "severity": f.severity.value,
            "evidenceSha256": f.evidence_sha256,
            # Surface proofreader trace so the team can audit downgrades.
            "proofreadVerdict": f.proofread_verdict,
            "proofreadReason": f.proofread_reason,
        }
        if f.cwe:
            props["cwe"] = f.cwe
            props["cweFamily"] = f.cwe_family
            props["cweFamilyName"] = FAMILIES.get(f.cwe_family, "")
        if f.possible_duplicate_of:
            props["possibleDuplicateOf"] = f.possible_duplicate_of
        results.append(
            {
                "ruleId": rule_id,
                "ruleIndex": idx,
                "level": _LEVEL_FOR[f.severity],
                "message": {"text": f"{f.title}: {f.description}"},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": f.path},
                            "region": {
                                "startLine": f.line_start,
                                "endLine": f.line_end,
                                "snippet": {"text": f.evidence},
                            },
                        }
                    }
                ],
                "properties": props,
            }
        )

    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "secreview",
                        "version": __version__,
                        "informationUri": "https://github.com/peleg/secreview",
                        "rules": rules,
                    }
                },
                "results": results,
            }
        ],
    }
