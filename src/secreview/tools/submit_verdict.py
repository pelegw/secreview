"""submit_verdict — used by the proofreader to accept / reject / downgrade a finding."""

from __future__ import annotations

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
        "For 'downgrade', set downgraded_to. Provide a one-paragraph reason citing "
        "specific lines or facts."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": ["accept", "reject", "downgrade"]},
            "reason": {"type": "string"},
            "downgraded_to": {
                "type": "string",
                "enum": ["low", "medium", "high", "critical"],
                "description": "Required if verdict='downgrade'.",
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
    ) -> str:
        if verdict == "downgrade" and downgraded_to is None:
            raise ToolError(
                "verdict='downgrade' requires downgraded_to (low|medium|high|critical)"
            )
        if verdict != "downgrade" and downgraded_to is not None:
            raise ToolError("downgraded_to only valid when verdict='downgrade'")
        sev = Severity(downgraded_to) if downgraded_to else None

        # Note: not a try/except — pydantic will raise ValidationError on bad
        # `verdict` strings; the loop wraps that as a tool error.
        v = VerdictWrite(
            verdict=verdict,  # type: ignore[arg-type]
            reason=reason,
            downgraded_to=sev,
        )
        self.holder.append(v)
        return f"verdict recorded: {verdict}"
