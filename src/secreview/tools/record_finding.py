"""record_finding — the model emits structured findings via this tool.

The implementation re-reads the cited code from disk so the recorded
`evidence` is verbatim, not whatever the model echoed. We also hash that
evidence; the proofreader will re-verify the hash before accepting.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from ..models import Finding, Severity
from ..scope import Scope
from .base import Tool, ToolError, ensure_in_scope, safe_resolve


class RecordFinding(Tool):
    name = "record_finding"
    description = (
        "Record a security finding. The harness will read the cited lines from "
        "disk and hash them — DO NOT echo code in this call; just point at it. "
        "Use the most specific [line_start, line_end] range that demonstrates "
        "the vulnerability."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Repo-relative file path."},
            "line_start": {"type": "integer", "minimum": 1},
            "line_end": {"type": "integer", "minimum": 1},
            "severity": {
                "type": "string",
                "enum": ["low", "medium", "high", "critical"],
            },
            "kind": {
                "type": "string",
                "description": (
                    "Vulnerability category, lowercase kebab-case. "
                    "Examples: sql-injection, command-injection, path-traversal, "
                    "broken-authz, hardcoded-secret, xss, ssrf, deserialization."
                ),
            },
            "title": {"type": "string", "description": "One-line summary."},
            "description": {
                "type": "string",
                "description": "Why this is a vulnerability and how it could be exploited.",
            },
        },
        "required": [
            "path",
            "line_start",
            "line_end",
            "severity",
            "kind",
            "title",
            "description",
        ],
        "additionalProperties": False,
    }

    def __init__(
        self, repo_root: Path, sink: list[Finding], scope: Scope | None = None
    ) -> None:
        self.repo_root = repo_root
        self.sink = sink
        self.scope = scope or Scope.all()

    async def call(
        self,
        path: str,
        line_start: int,
        line_end: int,
        severity: str,
        kind: str,
        title: str,
        description: str,
    ) -> str:
        if line_start > line_end:
            raise ToolError(f"line_start {line_start} > line_end {line_end}")

        target = safe_resolve(self.repo_root, path)
        if not target.exists():
            raise ToolError(f"no such file: {path}")
        if not target.is_file():
            raise ToolError(f"not a file: {path}")
        # Don't let the model record findings in files the team excluded.
        ensure_in_scope(self.repo_root, target, self.scope, is_dir=False)

        all_lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        if line_end > len(all_lines):
            raise ToolError(
                f"line_end {line_end} past end of file ({len(all_lines)} lines)"
            )

        evidence = "\n".join(all_lines[line_start - 1 : line_end])
        h = hashlib.sha256(evidence.encode("utf-8")).hexdigest()

        try:
            sev = Severity(severity)
        except ValueError as exc:
            raise ToolError(f"unknown severity {severity!r}") from exc

        f = Finding(
            path=path,
            line_start=line_start,
            line_end=line_end,
            evidence=evidence,
            evidence_sha256=h,
            severity=sev,
            kind=kind,
            title=title,
            description=description,
        )
        self.sink.append(f)
        return (
            f"recorded finding #{len(self.sink)}: {kind} at {path}:{line_start}-{line_end} "
            f"({severity}, sha256={h[:12]}...)"
        )
