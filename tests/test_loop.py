"""Agent-loop tests.

Each test uses a `ScriptedProvider` that returns a pre-baked sequence of
assistant messages. This isolates the loop from real LLMs and lets us assert
exact tool-call sequences, budget enforcement, and error recovery.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from secreview.loop import run_loop
from secreview.models import Finding, Message, ProfileConfig, ToolCallRequest
from secreview.provider.base import ProviderError
from secreview.tools import ReadFile, RecordFinding

_PROFILE = ProfileConfig(name="t", tool_call_style="native_json")


class ScriptedProvider:
    """Yields pre-baked responses in order. Records calls for inspection."""

    def __init__(self, responses: list[Message]) -> None:
        self._responses = list(responses)
        self.call_count = 0
        self.seen_messages: list[list[Message]] = []

    async def complete(self, *, model: str, profile: Any, messages, tools) -> Message:
        self.call_count += 1
        # Defensive copy so later mutations don't poison our record.
        self.seen_messages.append(list(messages))
        if not self._responses:
            raise AssertionError("ScriptedProvider exhausted; loop ran longer than expected")
        return self._responses.pop(0)


class FailingProvider:
    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    async def complete(self, **_: Any) -> Message:
        raise self.exc


def _assistant_text(text: str) -> Message:
    return Message(role="assistant", content=text)


def _assistant_call(name: str, args: dict[str, Any], id_: str = "c1") -> Message:
    return Message(
        role="assistant",
        content=None,
        tool_calls=[ToolCallRequest(id=id_, name=name, arguments=args)],
    )


def _assistant_multi(*calls: tuple[str, dict[str, Any]]) -> Message:
    return Message(
        role="assistant",
        content=None,
        tool_calls=[
            ToolCallRequest(id=f"c{i}", name=name, arguments=args)
            for i, (name, args) in enumerate(calls)
        ],
    )


# ----------------------------- basics ----------------------------- #


async def test_single_turn_text_terminates(fixture_repo: Path) -> None:
    provider = ScriptedProvider([_assistant_text("no bugs found")])
    messages, result = await run_loop(
        provider=provider,
        model="m",
        profile=_PROFILE,
        tools=[ReadFile(fixture_repo)],
        initial_messages=[Message(role="user", content="review")],
        turn_budget=5,
    )
    assert result.stop_reason == "no_more_tool_calls"
    assert result.turns_used == 1
    assert provider.call_count == 1
    assert messages[-1].content == "no bugs found"


async def test_executes_tool_call_then_terminates(fixture_repo: Path) -> None:
    provider = ScriptedProvider(
        [
            _assistant_call("read_file", {"path": "config.py"}),
            _assistant_text("done"),
        ]
    )
    messages, result = await run_loop(
        provider=provider,
        model="m",
        profile=_PROFILE,
        tools=[ReadFile(fixture_repo)],
        initial_messages=[Message(role="user", content="review")],
        turn_budget=5,
    )
    assert result.stop_reason == "no_more_tool_calls"
    assert result.turns_used == 2
    # Message stream: user → assistant(tool_call) → tool → assistant(text)
    roles = [m.role for m in messages]
    assert roles == ["user", "assistant", "tool", "assistant"]
    assert "SECRET_KEY" in messages[2].content  # ReadFile output


async def test_parallel_tool_calls(fixture_repo: Path) -> None:
    provider = ScriptedProvider(
        [
            _assistant_multi(
                ("read_file", {"path": "db.py"}),
                ("read_file", {"path": "auth.py"}),
            ),
            _assistant_text("ok"),
        ]
    )
    messages, _ = await run_loop(
        provider=provider,
        model="m",
        profile=_PROFILE,
        tools=[ReadFile(fixture_repo)],
        initial_messages=[Message(role="user", content="r")],
        turn_budget=5,
    )
    # Both tool results appear before the next assistant turn.
    tool_msgs = [m for m in messages if m.role == "tool"]
    assert len(tool_msgs) == 2
    ids = {m.tool_call_id for m in tool_msgs}
    assert ids == {"c0", "c1"}


# ----------------------------- error handling ----------------------------- #


async def test_tool_error_fed_back_loop_continues(fixture_repo: Path) -> None:
    provider = ScriptedProvider(
        [
            _assistant_call("read_file", {"path": "../escape.txt"}),
            _assistant_text("retried"),
        ]
    )
    messages, result = await run_loop(
        provider=provider,
        model="m",
        profile=_PROFILE,
        tools=[ReadFile(fixture_repo)],
        initial_messages=[Message(role="user", content="r")],
        turn_budget=5,
    )
    assert result.stop_reason == "no_more_tool_calls"
    tool_msg = next(m for m in messages if m.role == "tool")
    assert "ERROR" in tool_msg.content
    assert "escapes" in tool_msg.content


async def test_unknown_tool_fed_back(fixture_repo: Path) -> None:
    provider = ScriptedProvider(
        [
            _assistant_call("hack_the_planet", {}),
            _assistant_text("oops"),
        ]
    )
    messages, _ = await run_loop(
        provider=provider,
        model="m",
        profile=_PROFILE,
        tools=[ReadFile(fixture_repo)],
        initial_messages=[Message(role="user", content="r")],
        turn_budget=5,
    )
    tool_msg = next(m for m in messages if m.role == "tool")
    assert "unknown tool" in tool_msg.content
    assert "read_file" in tool_msg.content  # tells the model what IS available


async def test_bad_arguments_fed_back(fixture_repo: Path) -> None:
    provider = ScriptedProvider(
        [
            _assistant_call("read_file", {"wrong_arg": "x"}),
            _assistant_text("oops"),
        ]
    )
    messages, _ = await run_loop(
        provider=provider,
        model="m",
        profile=_PROFILE,
        tools=[ReadFile(fixture_repo)],
        initial_messages=[Message(role="user", content="r")],
        turn_budget=5,
    )
    tool_msg = next(m for m in messages if m.role == "tool")
    assert "ERROR" in tool_msg.content
    assert "bad arguments" in tool_msg.content
    assert "Schema" in tool_msg.content  # we surface the schema


async def test_provider_error_stops_with_error(fixture_repo: Path) -> None:
    provider = FailingProvider(ProviderError("upstream blew up"))
    _, result = await run_loop(
        provider=provider,
        model="m",
        profile=_PROFILE,
        tools=[ReadFile(fixture_repo)],
        initial_messages=[Message(role="user", content="r")],
        turn_budget=5,
    )
    assert result.stop_reason == "error"
    assert result.error == "upstream blew up"
    assert result.turns_used == 0


# ----------------------------- budget ----------------------------- #


async def test_budget_exhaustion(fixture_repo: Path) -> None:
    # Provider always responds with a tool call; loop must stop at budget=2.
    provider = ScriptedProvider(
        [_assistant_call("read_file", {"path": "config.py"}, id_=f"c{i}") for i in range(10)]
    )
    _, result = await run_loop(
        provider=provider,
        model="m",
        profile=_PROFILE,
        tools=[ReadFile(fixture_repo)],
        initial_messages=[Message(role="user", content="r")],
        turn_budget=2,
    )
    assert result.stop_reason == "budget_exhausted"
    assert result.turns_used == 2
    assert provider.call_count == 2


# ----------------------------- findings sink ----------------------------- #


async def test_findings_sink_threaded_into_result(fixture_repo: Path) -> None:
    sink: list[Finding] = []
    provider = ScriptedProvider(
        [
            _assistant_call(
                "record_finding",
                {
                    "path": "db.py",
                    "line_start": 14,
                    "line_end": 19,
                    "severity": "high",
                    "kind": "sql-injection",
                    "title": "SQLi via f-string",
                    "description": "user input concatenated into SELECT.",
                },
            ),
            _assistant_text("done"),
        ]
    )
    _, result = await run_loop(
        provider=provider,
        model="m",
        profile=_PROFILE,
        tools=[RecordFinding(fixture_repo, sink)],
        initial_messages=[Message(role="user", content="r")],
        turn_budget=5,
    )
    assert result.stop_reason == "no_more_tool_calls"
    assert len(result.findings) == 1
    assert result.findings[0].kind == "sql-injection"
    # Both the sink and the LoopResult.findings refer to the same content.
    assert sink[0].kind == "sql-injection"


async def test_progress_callback_fires(fixture_repo: Path) -> None:
    provider = ScriptedProvider([_assistant_text("ok")])
    events: list[str] = []
    await run_loop(
        provider=provider,
        model="m",
        profile=_PROFILE,
        tools=[ReadFile(fixture_repo)],
        initial_messages=[Message(role="user", content="r")],
        turn_budget=5,
        progress=events.append,
    )
    assert any("done" in e for e in events)


async def test_provider_sees_growing_message_history(fixture_repo: Path) -> None:
    provider = ScriptedProvider(
        [
            _assistant_call("read_file", {"path": "config.py"}),
            _assistant_text("ok"),
        ]
    )
    await run_loop(
        provider=provider,
        model="m",
        profile=_PROFILE,
        tools=[ReadFile(fixture_repo)],
        initial_messages=[Message(role="user", content="r")],
        turn_budget=5,
    )
    # First call: 1 message (user). Second call: 3 messages (user, assistant, tool).
    assert len(provider.seen_messages[0]) == 1
    assert len(provider.seen_messages[1]) == 3


async def test_terminator_tool_exits_loop(fixture_repo: Path) -> None:
    """submit_verdict is flagged is_terminator=True. After a successful call,
    the loop should exit even if more responses are queued."""
    from secreview.models import VerdictWrite
    from secreview.tools import SubmitVerdict

    holder: list[VerdictWrite] = []
    provider = ScriptedProvider(
        [
            _assistant_call(
                "submit_verdict",
                {"verdict": "accept", "reason": "..."},
            ),
            # If the loop did NOT exit, it would call complete() again and
            # consume this. We verify it doesn't.
            _assistant_call(
                "submit_verdict",
                {"verdict": "reject", "reason": "should not be called"},
            ),
        ]
    )
    messages, result = await run_loop(
        provider=provider,
        model="m",
        profile=_PROFILE,
        tools=[SubmitVerdict(holder)],
        initial_messages=[Message(role="user", content="r")],
        turn_budget=10,
    )
    assert result.stop_reason == "no_more_tool_calls"
    assert provider.call_count == 1  # ONE call, then exit
    assert len(holder) == 1
    assert holder[0].verdict == "accept"


async def test_terminator_error_does_not_exit_loop(fixture_repo: Path) -> None:
    """If the terminator tool call fails (bad args), the loop must continue
    so the model can retry. Otherwise a single bad call kills the proofreader."""
    from secreview.models import VerdictWrite
    from secreview.tools import SubmitVerdict

    holder: list[VerdictWrite] = []
    provider = ScriptedProvider(
        [
            # Bad: downgrade without downgraded_to → ToolError.
            _assistant_call(
                "submit_verdict",
                {"verdict": "downgrade", "reason": "..."},
            ),
            # Retry with valid args.
            _assistant_call(
                "submit_verdict",
                {"verdict": "accept", "reason": "ok"},
            ),
        ]
    )
    _, result = await run_loop(
        provider=provider,
        model="m",
        profile=_PROFILE,
        tools=[SubmitVerdict(holder)],
        initial_messages=[Message(role="user", content="r")],
        turn_budget=10,
    )
    assert result.stop_reason == "no_more_tool_calls"
    assert provider.call_count == 2  # error → continued → success → exit
    assert len(holder) == 1
    assert holder[0].verdict == "accept"


async def test_submit_verdict_corrected_kind(fixture_repo: Path) -> None:
    """corrected_kind canonicalizes aliases and is captured on the VerdictWrite."""
    from secreview.models import VerdictWrite
    from secreview.tools import SubmitVerdict

    holder: list[VerdictWrite] = []
    tool = SubmitVerdict(holder)
    await tool.call(
        verdict="accept", reason="real but mislabeled",
        corrected_kind="broken-authz",  # alias
    )
    assert holder[0].corrected_kind == "broken-access-control"


async def test_submit_verdict_rejects_unknown_kind(fixture_repo: Path) -> None:
    """An invented kind not in the closed vocabulary is a tool error, so the
    model can't smuggle a novel label past the schema."""
    from secreview.models import VerdictWrite
    from secreview.tools import SubmitVerdict
    from secreview.tools.base import ToolError

    holder: list[VerdictWrite] = []
    tool = SubmitVerdict(holder)
    with pytest.raises(ToolError):
        await tool.call(verdict="accept", reason="r", corrected_kind="totally-made-up")
    assert holder == []


async def test_runaway_loop_detected_and_terminated(fixture_repo: Path) -> None:
    """If the model emits identical (tool, args) repeatedly, the loop guard
    should terminate the section after _LOOP_DUPLICATE_THRESHOLD repetitions —
    not burn the whole turn budget on the same call."""
    from secreview.loop import _LOOP_DUPLICATE_THRESHOLD

    # Script the same read_file call back-to-back, threshold+2 times.
    same_call_msg = _assistant_call("read_file", {"path": "config.py"}, id_="c1")
    provider = ScriptedProvider(
        [same_call_msg] * (_LOOP_DUPLICATE_THRESHOLD + 2)
    )
    messages, result = await run_loop(
        provider=provider,
        model="m",
        profile=_PROFILE,
        tools=[ReadFile(fixture_repo)],
        initial_messages=[Message(role="user", content="r")],
        turn_budget=20,
    )
    assert result.stop_reason == "error"
    assert "runaway loop" in (result.error or "")
    # Should have stopped at threshold turns, not consumed all 20 turns.
    assert result.turns_used <= _LOOP_DUPLICATE_THRESHOLD


async def test_distinct_repeated_calls_dont_trigger_guard(
    fixture_repo: Path,
) -> None:
    """Sanity: the guard counts (tool, args) pairs, not just tool names.
    Calling read_file on three different files is fine."""
    provider = ScriptedProvider(
        [
            _assistant_call("read_file", {"path": "config.py"}, id_="c1"),
            _assistant_call("read_file", {"path": "db.py"}, id_="c2"),
            _assistant_call("read_file", {"path": "auth.py"}, id_="c3"),
            _assistant_text("done"),
        ]
    )
    _, result = await run_loop(
        provider=provider,
        model="m",
        profile=_PROFILE,
        tools=[ReadFile(fixture_repo)],
        initial_messages=[Message(role="user", content="r")],
        turn_budget=20,
    )
    assert result.stop_reason == "no_more_tool_calls"


async def test_scripted_exhaustion_surfaces_as_assertion(fixture_repo: Path) -> None:
    """Sanity-check: if the loop runs past the script, the test framework
    should see it as a bug. Demonstrates that ScriptedProvider's
    AssertionError propagates out of run_loop (since it isn't a ToolError or
    ProviderError)."""
    provider = ScriptedProvider([_assistant_call("read_file", {"path": "config.py"})])
    with pytest.raises(AssertionError, match="exhausted"):
        await run_loop(
            provider=provider,
            model="m",
            profile=_PROFILE,
            tools=[ReadFile(fixture_repo)],
            initial_messages=[Message(role="user", content="r")],
            turn_budget=5,
        )
