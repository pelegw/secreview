"""record_finding — the model emits structured findings via this tool.

The model QUOTES the buggy code (`anchor`) and the harness locates it to derive
the line range — line numbers are an output, not a model-typed input, which
removes the off-by-N / wrong-line / too-broad citation class. The model also
classifies with a CWE chosen coarse-to-fine (family, then specific weakness).

Legacy `line_start`/`line_end` + free-form `kind` are still accepted so recorded
replay transcripts keep working; new recipes drive the anchor + cwe path.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from ..anchor import AnchorNotFound, locate_anchor
from ..cwe import WORKING_SET, cwe_family, cwe_name, is_known_cwe, resolve_label
from ..models import Finding, Severity
from ..scope import Scope
from .base import Tool, ToolError, ensure_in_scope, safe_resolve


class RecordFinding(Tool):
    name = "record_finding"
    description = (
        "Record a security finding. QUOTE the exact buggy code in `anchor` "
        "(copied verbatim from the file — a line that demonstrates the bug); the "
        "harness locates it and records the line numbers for you. Classify with "
        "`cwe`: first decide the weakness family, then the specific CWE within it; "
        "if unsure of the specific weakness, use the family id itself."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Repo-relative file path."},
            "anchor": {
                "type": "string",
                "description": (
                    "The exact buggy code, copied verbatim from the file. The "
                    "harness finds this text to set the line range. Keep it to the "
                    "minimal span that demonstrates the bug."
                ),
            },
            "line_hint": {
                "type": "integer",
                "minimum": 1,
                "description": "Approximate line of the anchor; only used to disambiguate if it occurs more than once.",
            },
            "cwe": {
                "type": "string",
                "enum": WORKING_SET,
                "description": (
                    "CWE classification. Specific weakness (e.g. CWE-89) when you "
                    "know it, else the family id (e.g. CWE-137) as a coarse fallback, "
                    "or CWE-NONE for a non-security finding."
                ),
            },
            "severity": {
                "type": "string",
                "enum": ["informational", "low", "medium", "high", "critical"],
            },
            "title": {"type": "string", "description": "One-line summary."},
            "description": {
                "type": "string",
                "description": "Why this is a vulnerability and how it could be exploited.",
            },
            # --- legacy (recorded-transcript compatibility) ---
            "line_start": {"type": "integer", "minimum": 1},
            "line_end": {"type": "integer", "minimum": 1},
            "kind": {"type": "string", "description": "Legacy free-form category."},
        },
        "required": ["path", "severity", "title", "description"],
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
        severity: str,
        title: str,
        description: str,
        anchor: str | None = None,
        line_hint: int | None = None,
        cwe: str | None = None,
        line_start: int | None = None,
        line_end: int | None = None,
        kind: str | None = None,
    ) -> str:
        target = safe_resolve(self.repo_root, path)
        if not target.exists():
            raise ToolError(f"no such file: {path}")
        if not target.is_file():
            raise ToolError(f"not a file: {path}")
        # Don't let the model record findings in files the team excluded.
        ensure_in_scope(self.repo_root, target, self.scope, is_dir=False)

        all_lines = target.read_text(encoding="utf-8", errors="replace").splitlines()

        # --- locate: anchor (preferred) or legacy explicit lines ---
        if anchor is not None:
            try:
                line_start, line_end = locate_anchor(all_lines, anchor, line_hint)
            except AnchorNotFound as exc:
                raise ToolError(str(exc)) from exc
        elif line_start is not None and line_end is not None:
            if line_start > line_end:
                raise ToolError(f"line_start {line_start} > line_end {line_end}")
            if line_end > len(all_lines):
                raise ToolError(
                    f"line_end {line_end} past end of file ({len(all_lines)} lines)"
                )
        else:
            raise ToolError(
                "provide `anchor` (the exact buggy code, preferred) or both "
                "line_start and line_end"
            )

        evidence = "\n".join(all_lines[line_start - 1 : line_end])
        h = hashlib.sha256(evidence.encode("utf-8")).hexdigest()

        try:
            sev = Severity(severity)
        except ValueError as exc:
            raise ToolError(f"unknown severity {severity!r}") from exc

        # --- classify: cwe (preferred) or resolve a legacy kind label ---
        if cwe is not None:
            if not is_known_cwe(cwe):
                raise ToolError(f"unknown cwe {cwe!r}")
            cwe_id = cwe
        elif kind is not None:
            cwe_id = resolve_label(kind)
        else:
            cwe_id = "CWE-NONE"
        display_kind = kind if (kind and cwe is None) else cwe_name(cwe_id)

        f = Finding(
            path=path,
            line_start=line_start,
            line_end=line_end,
            evidence=evidence,
            evidence_sha256=h,
            severity=sev,
            kind=display_kind,
            cwe=cwe_id,
            cwe_family=cwe_family(cwe_id),
            title=title,
            description=description,
        )
        self.sink.append(f)
        return (
            f"recorded finding #{len(self.sink)}: {cwe_id} ({display_kind}) at "
            f"{path}:{line_start}-{line_end} ({severity}, sha256={h[:12]}...)"
        )
