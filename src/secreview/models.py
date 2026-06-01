"""Pydantic data models shared across the harness.

These are the wire-level and storage-level types. Keeping them in one module
makes the public contract obvious and gives a single place for schema bumps.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class Severity(StrEnum):
    # `informational` is below `low`: a real vulnerable pattern that is not
    # currently reachable/exploitable (dead branch, no callers, disabled by a
    # static flag) — latent, worth recording, but not a live issue.
    INFORMATIONAL = "informational"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    def at_least(self, threshold: "Severity") -> bool:
        order = [
            Severity.INFORMATIONAL,
            Severity.LOW,
            Severity.MEDIUM,
            Severity.HIGH,
            Severity.CRITICAL,
        ]
        return order.index(self) >= order.index(threshold)


class Finding(BaseModel):
    """A single security finding.

    `evidence_sha256` is the hash of the verbatim lines [line_start, line_end].
    The proofreader re-reads those lines and rejects the finding if the hash
    no longer matches — this is the rubber-stamp / staleness guardrail.
    """

    model_config = ConfigDict(extra="forbid")

    path: str = Field(description="Path relative to repo root.")
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    evidence: str = Field(description="The verbatim cited lines.")
    evidence_sha256: str = Field(description="sha256 of `evidence` for integrity checking.")
    severity: Severity
    kind: str = Field(description="Human-readable vulnerability category / CWE name.")
    # CWE classification (set when the reviewer used the cwe taxonomy; "" for
    # legacy free-form findings, which fall back to kind-based handling).
    cwe: str = Field(default="", description="Specific CWE id, e.g. 'CWE-89'.")
    cwe_family: str = Field(default="", description="CWE-699 family id, e.g. 'CWE-137'.")
    title: str
    description: str

    # Set by the proofreader stage; absent until then.
    proofread_verdict: Literal["accept", "reject", "downgrade"] | None = None
    proofread_reason: str | None = None
    proofread_downgraded_to: Severity | None = None
    # Proofreader may relabel a mis-categorized finding (e.g. a missing-rate-limit
    # the reviewer tagged as broken-access-control). Applied at materialization.
    proofread_corrected_kind: str | None = None
    # Non-destructive duplicate hint: descriptors ("path:start-end") of other kept
    # findings with the same CWE and an overlapping line range. Both findings are
    # retained; this is a triage signal, never an auto-merge.
    possible_duplicate_of: list[str] = Field(default_factory=list)


class ToolCallRequest(BaseModel):
    """A tool call as emitted by the model."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    arguments: dict[str, Any]


class ToolCallResult(BaseModel):
    """The harness's response to a tool call."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    content: str
    is_error: bool = False


Role = Literal["system", "user", "assistant", "tool"]


class Message(BaseModel):
    """A single turn in the conversation. Shape mirrors the OpenAI chat format,
    deliberately — we cross-walk to the OpenAI SDK with minimal mapping.

    `usage` and `timings` are populated by the provider on assistant messages
    that came back from the model. They're free-form dicts because each
    server (OpenAI / Anthropic / llama.cpp / vLLM) reports a slightly
    different shape; the aggregation layer normalizes.
    """

    model_config = ConfigDict(extra="forbid")

    role: Role
    content: str | None = None
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)
    tool_call_id: str | None = None  # set when role == "tool"
    # Per-call token accounting from the inference server. Common keys
    # (when present): input_tokens, output_tokens, cache_read_input_tokens,
    # cache_creation_input_tokens. Anthropic spells them differently from
    # OpenAI; we keep the raw shape and normalize at aggregation time.
    usage: dict[str, Any] | None = None
    # Per-call timing breakdown if the server provides it. llama.cpp reports
    # prompt_ms / predicted_ms / etc. via a `timings` field; OpenAI and
    # Anthropic do not expose timing data, so this is usually None for them.
    timings: dict[str, Any] | None = None


ToolCallStyle = Literal[
    "native_json",     # OpenAI-style native tool calling
    "prompted_json",   # JSON tool calls embedded in text (not yet wired)
    "hermes",          # Hermes/Nous-style XML-ish (not yet wired)
    "xml",             # XML tool calls (not yet wired)
    "anthropic_native",  # Anthropic Messages API tool_use blocks
]

Effort = Literal["low", "medium", "high", "xhigh", "max"]


class ProfileConfig(BaseModel):
    """Per-model behavior tuning. Loaded from src/secreview/provider/profiles/*.toml."""

    model_config = ConfigDict(extra="forbid")

    name: str
    tool_call_style: ToolCallStyle
    temperature: float = 0.0
    max_completion_tokens: int = 4096
    stop_tokens: list[str] = Field(default_factory=list)
    system_prompt_extra: str = ""
    # Some models (esp. prompted_json) need a synthetic "tools" section glued
    # into the system prompt. Toggle here.
    inject_tool_schema_in_system: bool = False

    # --- Anthropic-only knobs (ignored by other providers). ---
    # Adaptive thinking. When True, sends `thinking: {type: "adaptive"}` to
    # the Anthropic API. Recommended default on Opus 4.7 / 4.6 / Sonnet 4.6.
    anthropic_adaptive_thinking: bool = True
    # Effort level inside `output_config`. Controls reasoning depth + token
    # spend. None means omit (SDK default = "high"). "max" / "xhigh" are
    # Opus-tier only.
    anthropic_effort: Effort | None = None
    # Whether to attach a `cache_control: {ephemeral}` breakpoint to the
    # system block so tools+system get prefix-cached. Default True — it's
    # nearly free and our system prompt is identical across many calls.
    anthropic_cache_system: bool = True


class VerdictWrite(BaseModel):
    """One submit_verdict call, captured for application back onto a Finding."""

    model_config = ConfigDict(extra="forbid")

    verdict: Literal["accept", "reject", "downgrade"]
    reason: str
    downgraded_to: Severity | None = None
    corrected_kind: str | None = None
    # Proofreader may correct the CWE classification and/or relocate the finding
    # by quoting the real buggy code (the harness re-derives the line numbers).
    # corrected_path moves the finding to a different file (e.g. the live .py
    # when the reviewer cited a template that merely displays the code).
    corrected_cwe: str | None = None
    corrected_anchor: str | None = None
    corrected_path: str | None = None


class LoopResult(BaseModel):
    """Outcome of one agent-loop run."""

    model_config = ConfigDict(extra="forbid")

    findings: list[Finding]
    turns_used: int
    stop_reason: Literal["no_more_tool_calls", "budget_exhausted", "error"]
    error: str | None = None
