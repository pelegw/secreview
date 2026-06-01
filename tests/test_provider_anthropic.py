"""AnthropicProvider tests.

Covers:
- Wire-format translation in both directions (system extraction, tool_use,
  tool_result, multi-tool grouping, error flag, prompt-cache breakpoint).
- End-to-end with respx mocking api.anthropic.com.
- Network-guard integration (default-on blocks other hosts; opt-out works).
- API-key resolution from env var.
- Profile loading for the shipped Claude profiles.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
import respx

from secreview.models import Message, ProfileConfig, ToolCallRequest
from secreview.provider import AnthropicProvider, ProviderError, load_profile
from secreview.provider.anthropic_native import (
    _from_anthropic_response,
    _system_with_caching,
    _to_anthropic_messages,
    _tool_to_anthropic,
)
from secreview.provider.network_guard import EgressBlockedError
from secreview.tools import ReadFile

_BASE = "https://api.anthropic.com"
_ENDPOINT = f"{_BASE}/v1/messages"

_PROFILE = ProfileConfig(
    name="claude",
    tool_call_style="anthropic_native",
    max_completion_tokens=4096,
)


# ----------------------------- request translation ----------------------------- #


def test_system_extracted_to_top_level() -> None:
    system_text, msgs = _to_anthropic_messages(
        [
            Message(role="system", content="you are a reviewer"),
            Message(role="user", content="hi"),
        ],
        _PROFILE,
    )
    assert "you are a reviewer" in system_text
    assert msgs == [{"role": "user", "content": "hi"}]


def test_profile_system_extra_appended_to_system() -> None:
    p = _PROFILE.model_copy(update={"system_prompt_extra": "be terse"})
    system_text, _ = _to_anthropic_messages(
        [Message(role="system", content="you are a reviewer")], p
    )
    assert "you are a reviewer" in system_text
    assert "be terse" in system_text


def test_assistant_with_tool_call_translates() -> None:
    _, msgs = _to_anthropic_messages(
        [
            Message(role="user", content="r"),
            Message(
                role="assistant",
                content=None,
                tool_calls=[
                    ToolCallRequest(id="t1", name="read_file", arguments={"path": "x"})
                ],
            ),
        ],
        _PROFILE,
    )
    [user, asst] = msgs
    assert user == {"role": "user", "content": "r"}
    assert asst["role"] == "assistant"
    [block] = asst["content"]
    assert block == {"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": "x"}}


def test_assistant_with_text_and_tool_call() -> None:
    _, msgs = _to_anthropic_messages(
        [
            Message(role="user", content="r"),
            Message(
                role="assistant",
                content="thinking out loud",
                tool_calls=[
                    ToolCallRequest(id="t1", name="grep", arguments={"pattern": "x"})
                ],
            ),
        ],
        _PROFILE,
    )
    blocks = msgs[1]["content"]
    assert blocks[0] == {"type": "text", "text": "thinking out loud"}
    assert blocks[1]["type"] == "tool_use"


def test_tool_message_becomes_user_with_tool_result() -> None:
    _, msgs = _to_anthropic_messages(
        [
            Message(role="user", content="r"),
            Message(role="assistant", tool_calls=[ToolCallRequest(id="t1", name="n", arguments={})]),
            Message(role="tool", content="result text", tool_call_id="t1"),
        ],
        _PROFILE,
    )
    # 3 messages: user, assistant, user (with tool_result)
    assert msgs[2]["role"] == "user"
    [block] = msgs[2]["content"]
    assert block == {"type": "tool_result", "tool_use_id": "t1", "content": "result text"}


def test_tool_error_flagged_with_is_error() -> None:
    _, msgs = _to_anthropic_messages(
        [
            Message(role="assistant", tool_calls=[ToolCallRequest(id="t1", name="n", arguments={})]),
            Message(role="tool", content="ERROR: bad path", tool_call_id="t1"),
        ],
        _PROFILE,
    )
    [block] = msgs[-1]["content"]
    assert block["is_error"] is True


def test_consecutive_tool_results_merged_into_one_user_message() -> None:
    _, msgs = _to_anthropic_messages(
        [
            Message(
                role="assistant",
                tool_calls=[
                    ToolCallRequest(id="t1", name="n", arguments={}),
                    ToolCallRequest(id="t2", name="n", arguments={}),
                ],
            ),
            Message(role="tool", content="r1", tool_call_id="t1"),
            Message(role="tool", content="r2", tool_call_id="t2"),
        ],
        _PROFILE,
    )
    # One assistant message + ONE user message containing two tool_result blocks
    [asst, user] = msgs
    assert asst["role"] == "assistant"
    assert user["role"] == "user"
    assert [b["tool_use_id"] for b in user["content"]] == ["t1", "t2"]


def test_tool_message_without_tool_call_id_raises() -> None:
    with pytest.raises(ProviderError, match="tool_call_id"):
        _to_anthropic_messages([Message(role="tool", content="x")], _PROFILE)


def test_system_with_caching_attaches_cache_control() -> None:
    blocks = _system_with_caching("hello", _PROFILE)
    assert isinstance(blocks, list)
    assert blocks[0]["cache_control"] == {"type": "ephemeral"}
    assert blocks[0]["text"] == "hello"


def test_system_caching_can_be_disabled_via_profile() -> None:
    p = _PROFILE.model_copy(update={"anthropic_cache_system": False})
    [block] = _system_with_caching("hello", p)
    assert "cache_control" not in block


def test_empty_system_returns_not_given() -> None:
    import anthropic

    assert _system_with_caching("", _PROFILE) is anthropic.NOT_GIVEN


def test_tool_translation_uses_input_schema(tmp_path: Any) -> None:
    out = _tool_to_anthropic(ReadFile(tmp_path))
    # Anthropic uses `input_schema`, NOT `parameters`.
    assert out["name"] == "read_file"
    assert "input_schema" in out
    assert "parameters" not in out


# ----------------------------- response parsing ----------------------------- #


class _FakeBlock:
    def __init__(self, **kw): self.__dict__.update(kw)


def test_text_only_response() -> None:
    resp = _FakeBlock(content=[_FakeBlock(type="text", text="ok")])
    m = _from_anthropic_response(resp)
    assert m.role == "assistant"
    assert m.content == "ok"
    assert m.tool_calls == []


def test_tool_use_response() -> None:
    resp = _FakeBlock(
        content=[
            _FakeBlock(type="tool_use", id="t1", name="read_file", input={"path": "db.py"}),
        ]
    )
    m = _from_anthropic_response(resp)
    [tc] = m.tool_calls
    assert tc.name == "read_file"
    assert tc.arguments == {"path": "db.py"}


def test_thinking_block_ignored() -> None:
    """Anthropic streams thinking blocks; the loop only consumes text + tool_calls."""
    resp = _FakeBlock(
        content=[
            _FakeBlock(type="thinking", thinking="lots of reasoning here"),
            _FakeBlock(type="text", text="final answer"),
        ]
    )
    m = _from_anthropic_response(resp)
    assert m.content == "final answer"
    assert "reasoning" not in (m.content or "")


def test_tool_use_with_string_input_parsed_as_json() -> None:
    """Defensive: some intermediaries deliver `input` as a JSON string."""
    resp = _FakeBlock(
        content=[_FakeBlock(type="tool_use", id="t1", name="n", input='{"x": 1}')]
    )
    m = _from_anthropic_response(resp)
    assert m.tool_calls[0].arguments == {"x": 1}


def test_tool_use_with_invalid_string_input_raises() -> None:
    resp = _FakeBlock(
        content=[_FakeBlock(type="tool_use", id="t1", name="n", input="{bad json")]
    )
    with pytest.raises(ProviderError, match="non-JSON"):
        _from_anthropic_response(resp)


def test_tool_use_with_non_object_input_raises() -> None:
    resp = _FakeBlock(
        content=[_FakeBlock(type="tool_use", id="t1", name="n", input='"a string"')]
    )
    with pytest.raises(ProviderError, match="must be an object"):
        _from_anthropic_response(resp)


# ----------------------------- end-to-end via respx ----------------------------- #


def _api_response(
    *, text: str | None = None, tool_use: dict | None = None
) -> dict[str, Any]:
    """Minimal valid Messages API response body."""
    blocks: list[dict[str, Any]] = []
    if text is not None:
        blocks.append({"type": "text", "text": text})
    if tool_use is not None:
        blocks.append({"type": "tool_use", **tool_use})
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "content": blocks,
        "model": "claude-opus-4-7",
        "stop_reason": "tool_use" if tool_use else "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }


@respx.mock
async def test_end_to_end_tool_call(tmp_path: Any) -> None:
    respx.post(_ENDPOINT).mock(
        return_value=httpx.Response(
            200,
            json=_api_response(
                tool_use={
                    "id": "toolu_1",
                    "name": "read_file",
                    "input": {"path": "db.py"},
                }
            ),
        )
    )
    p = AnthropicProvider(base_url=_BASE, api_key="sk-test")
    out = await p.complete(
        model="claude-opus-4-7",
        profile=_PROFILE,
        messages=[Message(role="user", content="review")],
        tools=[ReadFile(tmp_path)],
    )
    [tc] = out.tool_calls
    assert tc.name == "read_file"
    assert tc.arguments == {"path": "db.py"}


@respx.mock
async def test_anthropic_usage_captured(tmp_path: Any) -> None:
    """Anthropic's usage block (with cache_read/creation when caching) lands on Message.usage."""
    respx.post(_ENDPOINT).mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "ok"}],
                "model": "claude-opus-4-7",
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {
                    "input_tokens": 1500,
                    "output_tokens": 12,
                    "cache_read_input_tokens": 1200,
                    "cache_creation_input_tokens": 300,
                },
            },
        )
    )
    p = AnthropicProvider(base_url=_BASE, api_key="sk-test")
    out = await p.complete(
        model="claude-opus-4-7",
        profile=_PROFILE,
        messages=[Message(role="user", content="x")],
        tools=[],
    )
    assert out.usage == {
        "input_tokens": 1500,
        "output_tokens": 12,
        "cache_read_input_tokens": 1200,
        "cache_creation_input_tokens": 300,
    }
    # Anthropic doesn't expose timings.
    assert out.timings is None


@respx.mock
async def test_end_to_end_text_response(tmp_path: Any) -> None:
    respx.post(_ENDPOINT).mock(
        return_value=httpx.Response(200, json=_api_response(text="done"))
    )
    p = AnthropicProvider(base_url=_BASE, api_key="sk-test")
    out = await p.complete(
        model="claude-opus-4-7",
        profile=_PROFILE,
        messages=[Message(role="user", content="r")],
        tools=[],
    )
    assert out.content == "done"


@respx.mock
async def test_request_includes_thinking_and_effort(tmp_path: Any) -> None:
    """Verify the wire payload carries adaptive thinking + effort from profile."""
    captured: dict[str, Any] = {}

    def capture(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=_api_response(text="ok"))

    respx.post(_ENDPOINT).mock(side_effect=capture)
    p = AnthropicProvider(base_url=_BASE, api_key="sk-test")
    profile = _PROFILE.model_copy(
        update={"anthropic_adaptive_thinking": True, "anthropic_effort": "high"}
    )
    await p.complete(
        model="claude-opus-4-7",
        profile=profile,
        messages=[
            Message(role="system", content="you are a reviewer"),
            Message(role="user", content="r"),
        ],
        tools=[ReadFile(tmp_path)],
    )
    body = captured["body"]
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"] == {"effort": "high"}
    # System block carries the cache breakpoint.
    [sys_block] = body["system"]
    assert sys_block["cache_control"] == {"type": "ephemeral"}
    # Tools use input_schema, not parameters.
    [tool] = body["tools"]
    assert "input_schema" in tool


@respx.mock
async def test_non_anthropic_style_rejected(tmp_path: Any) -> None:
    p = AnthropicProvider(base_url=_BASE, api_key="sk-test")
    bad_profile = ProfileConfig(name="x", tool_call_style="native_json")
    with pytest.raises(NotImplementedError, match="anthropic_native"):
        await p.complete(
            model="m",
            profile=bad_profile,
            messages=[Message(role="user", content="x")],
            tools=[],
        )


@respx.mock
async def test_http_error_wrapped_as_provider_error() -> None:
    respx.post(_ENDPOINT).mock(return_value=httpx.Response(500, json={"error": "boom"}))
    p = AnthropicProvider(base_url=_BASE, api_key="sk-test")
    with pytest.raises(ProviderError, match="Anthropic"):
        await p.complete(
            model="m",
            profile=_PROFILE,
            messages=[Message(role="user", content="x")],
            tools=[],
        )


# ----------------------------- API key resolution ----------------------------- #


def test_explicit_api_key_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "env-key")
    p = AnthropicProvider(api_key="explicit-key")
    # The SDK stashes the resolved key; we don't read it back, but constructing
    # without error means the key was accepted.
    assert p is not None


def test_env_var_used_when_no_explicit_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "from-env")
    p = AnthropicProvider()
    assert p is not None


def test_missing_key_raises_provider_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ProviderError, match="API key not found"):
        AnthropicProvider()


def test_custom_env_var_honored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("MY_CUSTOM_KEY", "from-custom")
    p = AnthropicProvider(api_key_env="MY_CUSTOM_KEY")
    assert p is not None


# ----------------------------- network guard ----------------------------- #


async def test_strict_local_blocks_other_hosts() -> None:
    """Default strict_local=True installs the AllowlistTransport. Hitting any
    other host fails with EgressBlockedError before reaching the network."""
    p = AnthropicProvider(api_key="sk-test", strict_local=True)
    inner = p._client._client  # type: ignore[attr-defined]
    with pytest.raises(EgressBlockedError, match="attacker.local"):
        await inner.get("http://attacker.local/")


async def test_strict_local_false_no_guard() -> None:
    p = AnthropicProvider(api_key="sk-test", strict_local=False)
    inner = p._client._client  # type: ignore[attr-defined]
    # Real network attempt; we expect ANY error here other than EgressBlockedError.
    try:
        await inner.get("http://this-host-does-not-exist.invalid/")
    except Exception as exc:
        assert not isinstance(exc, EgressBlockedError), exc
        return
    pytest.fail("expected a network error when hitting a nonexistent host")


# ----------------------------- profile loading ----------------------------- #


def test_claude_opus_profile_loads() -> None:
    p = load_profile("claude-opus-4-7")
    assert p.tool_call_style == "anthropic_native"
    assert p.anthropic_adaptive_thinking is True
    assert p.anthropic_effort == "xhigh"
    assert p.anthropic_cache_system is True


def test_claude_sonnet_profile_loads() -> None:
    p = load_profile("claude-sonnet-4-6")
    assert p.tool_call_style == "anthropic_native"
    assert p.anthropic_effort == "medium"
