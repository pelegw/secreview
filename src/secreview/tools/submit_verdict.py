"""submit_verdict — used by the proofreader to accept / reject / downgrade a finding."""

from __future__ import annotations

from ..cwe import WORKING_SET, is_known_cwe
from ..kinds import CANONICAL_KINDS, canonical_kind
from ..models import Severity, VerdictWrite
from .base import Tool, ToolError


class SubmitVerdict(Tool):
    name = "submit_verdict"
    # Once a verdict is recorded, the loop should stop. Some models will
    # otherwise keep re-submitting the same verdict every turn, burning
    # context with no value.
    is_terminator = True
    description = (
        "Submit your verdict on the candidate finding under review. Choose 'accept' "
        "if the cited code actually demonstrates the claimed vulnerability, 'reject' "
        "if it does not (false positive), or 'downgrade' to lower the severity. "
        "For 'downgrade', set downgraded_to. Set corrected_kind if the reviewer's "
        "category label is wrong (e.g. a missing-rate-limit tagged broken-access-control); "
        "this is independent of the verdict. Provide a one-paragraph reason citing "
        "specific lines or facts."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": ["accept", "reject", "downgrade"]},
            "reason": {"type": "string"},
            "downgraded_to": {
                "type": "string",
                "enum": ["informational", "low", "medium", "high", "critical"],
                "description": (
                    "Required if verdict='downgrade'. Use 'informational' for a real "
                    "vulnerable pattern that is NOT reachable in this build (dead "
                    "branch, no callers, disabled by a static flag) — latent, not live."
                ),
            },
            "corrected_cwe": {
                "type": "string",
                "enum": WORKING_SET,
                "description": (
                    "Set ONLY if the reviewer's CWE classification is wrong; pick the "
                    "correct CWE (or family id) from the list. Leave unset if it's right."
                ),
            },
            "corrected_anchor": {
                "type": "string",
                "description": (
                    "If the cited lines point at the wrong place, you MUST set this: "
                    "quote the exact buggy code verbatim (not a description) and the "
                    "harness relocates the finding to it. Do not merely explain the "
                    "right location in `reason` — put the code here."
                ),
            },
            "corrected_path": {
                "type": "string",
                "description": (
                    "Set with corrected_anchor when the real buggy code is in a "
                    "DIFFERENT file than cited (e.g. the live .py when the reviewer "
                    "cited a template that only displays the code). Repo-relative path."
                ),
            },
            "corrected_kind": {
                "type": "string",
                "enum": sorted(CANONICAL_KINDS),
                "description": "Legacy free-form relabel; prefer corrected_cwe.",
            },
        },
        "required": ["verdict", "reason"],
        "additionalProperties": False,
    }

    def __init__(self, holder: list[VerdictWrite]) -> None:
        self.holder = holder

    async def call(
        self,
        verdict: str,
        reason: str,
        downgraded_to: str | None = None,
        corrected_cwe: str | None = None,
        corrected_anchor: str | None = None,
        corrected_path: str | None = None,
        corrected_kind: str | None = None,
    ) -> str:
        if verdict == "downgrade" and downgraded_to is None:
            raise ToolError(
                "verdict='downgrade' requires downgraded_to "
                "(informational|low|medium|high|critical)"
            )
        if verdict != "downgrade" and downgraded_to is not None:
            raise ToolError("downgraded_to only valid when verdict='downgrade'")
        sev = Severity(downgraded_to) if downgraded_to else None

        if corrected_cwe is not None and not is_known_cwe(corrected_cwe):
            raise ToolError(f"corrected_cwe {corrected_cwe!r} is not a known CWE")
        if corrected_path is not None and corrected_anchor is None:
            raise ToolError("corrected_path requires corrected_anchor")

        # Canonicalize a legacy relabel (accept aliases like 'broken-authz');
        # reject a label that isn't in the closed vocabulary.
        fixed_kind: str | None = None
        if corrected_kind is not None:
            fixed_kind = canonical_kind(corrected_kind)
            if fixed_kind not in CANONICAL_KINDS:
                raise ToolError(
                    f"corrected_kind {corrected_kind!r} is not a known category"
                )

        # Note: not a try/except — pydantic will raise ValidationError on bad
        # `verdict` strings; the loop wraps that as a tool error.
        v = VerdictWrite(
            verdict=verdict,  # type: ignore[arg-type]
            reason=reason,
            downgraded_to=sev,
            corrected_cwe=corrected_cwe,
            corrected_anchor=corrected_anchor,
            corrected_path=corrected_path,
            corrected_kind=fixed_kind,
        )
        self.holder.append(v)
        return f"verdict recorded: {verdict}"
