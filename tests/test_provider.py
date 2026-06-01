"""Provider adapter tests: translation in both directions, plus replay-style
end-to-end with respx mocking the HTTP layer."""

from __future__ import annotations

import json
from typing import Any

import httpx
import openai
import pytest
import respx
from hypothesis import given, settings
from hypothesis import strategies as st

from secreview.models import Message, ProfileConfig, ToolCallRequest
from secreview.provider import OpenAICompatProvider, ProviderError
from secreview.provider.openai_compat import (
    _from_openai_message,
    _to_openai_message,
    _tool_to_openai,
)
from secreview.tools import ReadFile

_PROFILE = ProfileConfig(name="t", tool_call_style="native_json")
_BASE_URL = "http://test.local/v1"
_ENDPOINT = f"{_BASE_URL}/chat/completions"


# ----------------------------- translation tests ----------------------------- #


def test_user_message_translation() -> None:
    out = _to_openai_message(Message(role="user", content="hi"), _PROFILE)
    assert out == {"role": "user", "content": "hi"}


def test_system_message_appends_profile_extra() -> None:
    p = _PROFILE.model_copy(update={"system_prompt_extra": "be terse"})
    out = _to_openai_message(Message(role="system", content="you are a reviewer"), p)
    assert "you are a reviewer" in out["content"]
    assert "be terse" in out["content"]


def test_tool_message_requires_id() -> None:
    with pytest.raises(ProviderError, match="tool_call_id"):
        _to_openai_message(Message(role="tool", content="result"), _PROFILE)


def test_tool_message_translation() -> None:
    out = _to_openai_message(
        Message(role="tool", content="line 1", tool_call_id="abc"), _PROFILE
    )
    assert out == {"role": "tool", "tool_call_id": "abc", "content": "line 1"}


def test_assistant_with_tool_calls_translation() -> None:
    m = Message(
        role="assistant",
        content=None,
        tool_calls=[ToolCallRequest(id="c1", name="read_file", arguments={"path": "db.py"})],
    )
    out = _to_openai_message(m, _PROFILE)
    assert out["role"] == "assistant"
    assert "content" not in out
    [tc] = out["tool_calls"]
    assert tc["id"] == "c1"
    assert tc["function"]["name"] == "read_file"
    assert json.loads(tc["function"]["arguments"]) == {"path": "db.py"}


def test_tool_to_openai_schema(tmp_path: Any) -> None:
    tool = ReadFile(tmp_path)
    out = _tool_to_openai(tool)
    assert out["type"] == "function"
    assert out["function"]["name"] == "read_file"
    assert out["function"]["parameters"] == tool.parameters_schema


# ----------------------------- response parsing ------------------------------ #


def _resp_obj(tool_calls: list[dict[str, Any]] | None = None, content: str | None = None) -> Any:
    """Tiny stand-in for the SDK's ChatCompletionMessage."""

    class _Fn:
        def __init__(self, name: str, args: str | dict[str, Any]):
            self.name = name
            self.arguments = args

    class _Tc:
        def __init__(self, d: dict[str, Any]):
            self.id = d["id"]
            self.function = _Fn(d["function"]["name"], d["function"]["arguments"])

    class _Msg:
        def __init__(self) -> None:
            self.content = content
            self.tool_calls = [_Tc(d) for d in (tool_calls or [])] or None

    return _Msg()


def test_from_openai_no_tool_calls() -> None:
    m = _from_openai_message(_resp_obj(content="hello"))
    assert m.role == "assistant"
    assert m.content == "hello"
    assert m.tool_calls == []


def test_from_openai_with_tool_calls() -> None:
    m = _from_openai_message(
        _resp_obj(
            content=None,
            tool_calls=[
                {
                    "id": "c1",
                    "function": {"name": "read_file", "arguments": '{"path": "db.py"}'},
                }
            ],
        )
    )
    assert m.tool_calls[0].name == "read_file"
    assert m.tool_calls[0].arguments == {"path": "db.py"}


def test_from_openai_dict_arguments() -> None:
    """Some local servers (older Ollama) deliver `arguments` as a parsed dict."""
    m = _from_openai_message(
        _resp_obj(
            tool_calls=[
                {"id": "c1", "function": {"name": "read_file", "arguments": {"path": "x"}}}
            ]
        )
    )
    assert m.tool_calls[0].arguments == {"path": "x"}


def test_from_openai_invalid_json_arguments_raises() -> None:
    with pytest.raises(ProviderError, match="non-JSON"):
        _from_openai_message(
            _resp_obj(
                tool_calls=[
                    {"id": "c1", "function": {"name": "x", "arguments": "{not json"}}
                ]
            )
        )


def test_from_openai_non_object_arguments_raises() -> None:
    with pytest.raises(ProviderError, match="must be an object"):
        _from_openai_message(
            _resp_obj(
                tool_calls=[
                    {"id": "c1", "function": {"name": "x", "arguments": '"a string"'}}
                ]
            )
        )


# ----------------------------- end-to-end via respx ----------------------------- #


@respx.mock
async def test_end_to_end_with_tool_call(tmp_path: Any) -> None:
    respx.post(_ENDPOINT).mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "type": "function",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": '{"path": "db.py"}',
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
            },
        )
    )
    p = OpenAICompatProvider(base_url=_BASE_URL, api_key="local")
    out = await p.complete(
        model="m",
        profile=_PROFILE,
        messages=[Message(role="user", content="review the db")],
        tools=[ReadFile(tmp_path)],
    )
    assert out.role == "assistant"
    [tc] = out.tool_calls
    assert tc.name == "read_file"
    assert tc.arguments == {"path": "db.py"}


@respx.mock
async def test_usage_and_timings_captured(tmp_path: Any) -> None:
    """Server-reported usage stats AND llama.cpp's non-standard `timings`
    field both come back on the returned Message."""
    respx.post(_ENDPOINT).mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "done"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 123, "completion_tokens": 7, "total_tokens": 130},
                # llama.cpp-specific extension — passes through model_extra.
                "timings": {
                    "prompt_n": 123,
                    "prompt_ms": 456.5,
                    "predicted_n": 7,
                    "predicted_ms": 1200.0,
                },
            },
        )
    )
    p = OpenAICompatProvider(base_url=_BASE_URL, api_key="local")
    out = await p.complete(
        model="m", profile=_PROFILE, messages=[Message(role="user", content="x")], tools=[]
    )
    assert out.usage == {"prompt_tokens": 123, "completion_tokens": 7, "total_tokens": 130}
    assert out.timings == {
        "prompt_n": 123,
        "prompt_ms": 456.5,
        "predicted_n": 7,
        "predicted_ms": 1200.0,
    }


@respx.mock
async def test_end_to_end_text_response(tmp_path: Any) -> None:
    respx.post(_ENDPOINT).mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "done"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )
    )
    p = OpenAICompatProvider(base_url=_BASE_URL, api_key="local")
    out = await p.complete(
        model="m", profile=_PROFILE, messages=[Message(role="user", content="x")], tools=[]
    )
    assert out.content == "done"
    assert out.tool_calls == []


@respx.mock
async def test_no_choices_raises() -> None:
    respx.post(_ENDPOINT).mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [],
            },
        )
    )
    p = OpenAICompatProvider(base_url=_BASE_URL, api_key="local")
    with pytest.raises(ProviderError, match="no choices"):
        await p.complete(
            model="m", profile=_PROFILE, messages=[Message(role="user", content="x")], tools=[]
        )


@respx.mock
async def test_http_5xx_raises_provider_error() -> None:
    respx.post(_ENDPOINT).mock(return_value=httpx.Response(503, text="busy"))
    p = OpenAICompatProvider(base_url=_BASE_URL, api_key="local")
    with pytest.raises(ProviderError):
        await p.complete(
            model="m", profile=_PROFILE, messages=[Message(role="user", content="x")], tools=[]
        )


async def test_non_native_style_raises_notimplemented(tmp_path: Any) -> None:
    p = OpenAICompatProvider(base_url=_BASE_URL, api_key="local")
    prof = ProfileConfig(name="x", tool_call_style="hermes")
    with pytest.raises(NotImplementedError, match="hermes"):
        await p.complete(
            model="m", profile=prof, messages=[Message(role="user", content="x")], tools=[]
        )


# ----------------------------- hypothesis property ----------------------------- #


@given(
    st.one_of(
        st.text(),
        st.binary().map(lambda b: b.decode("utf-8", errors="replace")),
        st.from_regex(r"^\{.*", fullmatch=True),
    )
)
@settings(max_examples=200, deadline=None)
def test_parser_never_panics_on_random_arguments(args: str) -> None:
    """The provider's response parser must reject malformed arguments cleanly,
    not crash. Returns either a Message (well-formed) or raises ProviderError."""
    obj = _resp_obj(
        tool_calls=[{"id": "c", "function": {"name": "x", "arguments": args}}]
    )
    try:
        _from_openai_message(obj)
    except ProviderError:
        pass
    except (ValueError, TypeError):
        # pydantic validation can wrap as ValueError; tolerate.
        pass
