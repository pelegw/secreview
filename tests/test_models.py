"""Smoke tests for the pydantic models."""

from secreview.models import (
    Finding,
    LoopResult,
    Message,
    ProfileConfig,
    Severity,
    ToolCallRequest,
)


def test_severity_at_least() -> None:
    assert Severity.CRITICAL.at_least(Severity.LOW)
    assert Severity.MEDIUM.at_least(Severity.LOW)
    assert not Severity.LOW.at_least(Severity.HIGH)
    assert Severity.HIGH.at_least(Severity.HIGH)


def test_finding_rejects_extra_keys() -> None:
    import pydantic

    try:
        Finding(
            path="a.py",
            line_start=1,
            line_end=2,
            evidence="x",
            evidence_sha256="0" * 64,
            severity=Severity.LOW,
            kind="x",
            title="t",
            description="d",
            this_key_does_not_exist=True,  # type: ignore[call-arg]
        )
    except pydantic.ValidationError:
        return
    raise AssertionError("expected ValidationError for extra key")


def test_finding_round_trip() -> None:
    f = Finding(
        path="db.py",
        line_start=14,
        line_end=19,
        evidence="def get_user(...): ...",
        evidence_sha256="a" * 64,
        severity=Severity.HIGH,
        kind="sql-injection",
        title="SQLi via f-string",
        description="...",
    )
    round_tripped = Finding.model_validate_json(f.model_dump_json())
    assert round_tripped == f


def test_message_with_tool_call() -> None:
    m = Message(
        role="assistant",
        content=None,
        tool_calls=[ToolCallRequest(id="c1", name="read_file", arguments={"path": "db.py"})],
    )
    assert m.tool_calls[0].name == "read_file"
    assert m.tool_calls[0].arguments == {"path": "db.py"}


def test_profile_config_defaults() -> None:
    p = ProfileConfig(name="x", tool_call_style="native_json")
    assert p.temperature == 0.0
    assert p.max_completion_tokens == 4096
    assert p.stop_tokens == []


def test_loop_result() -> None:
    r = LoopResult(findings=[], turns_used=3, stop_reason="no_more_tool_calls")
    assert r.error is None
