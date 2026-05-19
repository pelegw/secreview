"""SARIF 2.1.0 emission.

Maps our `Finding` model onto the SARIF result schema. Output validates
against the official SARIF 2.1.0 JSON Schema (draft-04) via jsonschema; the
test for this lives at tests/test_sarif_schema.py.
"""

from __future__ import annotations

from typing import Any

from .. import __version__
from ..models import Finding, Severity

# Severity → SARIF `level`. SARIF distinguishes only four levels; we collapse
# critical and high together into "error" but preserve the actual severity in
# `properties.severity` for tools that want it back.
_LEVEL_FOR: dict[Severity, str] = {
    Severity.CRITICAL: "error",
    Severity.HIGH: "error",
    Severity.MEDIUM: "warning",
    Severity.LOW: "note",
}


def emit_sarif(findings: list[Finding]) -> dict[str, Any]:
    """Render `findings` as a SARIF 2.1.0 document (a Python dict; caller serializes)."""
    rule_index: dict[str, int] = {}
    rules: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []

    for f in findings:
        idx = rule_index.get(f.kind)
        if idx is None:
            idx = len(rules)
            rule_index[f.kind] = idx
            rules.append(
                {
                    "id": f.kind,
                    "name": f.kind,
                    "shortDescription": {"text": f.kind.replace("-", " ")},
                    "defaultConfiguration": {"level": _LEVEL_FOR[f.severity]},
                }
            )

        results.append(
            {
                "ruleId": f.kind,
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
                "properties": {
                    "severity": f.severity.value,
                    "evidenceSha256": f.evidence_sha256,
                    # Surface proofreader trace so the team can audit downgrades.
                    "proofreadVerdict": f.proofread_verdict,
                    "proofreadReason": f.proofread_reason,
                },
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
