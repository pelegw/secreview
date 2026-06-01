"""OpenAI-compatible provider — one adapter for Ollama, vLLM, llama.cpp, LM Studio, TGI.

Only `native_json` tool-call style is implemented today. Other styles raise
`NotImplementedError` so a profile mis-tagged as `prompted_json` fails loudly
rather than silently degrading to text-only output.
"""

from __future__ import annotations

import json
from typing import Any

import openai

from ..models import Message, ProfileConfig, ToolCallRequest
from ..tools.base import Tool
from .base import ProviderError
from .network_guard import guarded_async_client


class OpenAICompatProvider:
    """Adapter over `openai.AsyncOpenAI` pointed at a local server.

    `base_url` should include the `/v1` suffix the server expects
    (e.g. 'http://localhost:11434/v1' for Ollama).
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str = "local",
        strict_local: bool = True,
        request_timeout_s: float = 600.0,
        client: openai.AsyncOpenAI | None = None,
    ) -> None:
        if client is not None:
            # Caller-supplied client: respect it as-is. They opted into
            # whatever transport they configured.
            self._client = client
        elif strict_local:
            # Default: wrap our own httpx client with the egress guard.
            self._client = openai.AsyncOpenAI(
                base_url=base_url,
                api_key=api_key,
                http_client=guarded_async_client(base_url),
                timeout=request_timeout_s,
            )
        else:
            self._client = openai.AsyncOpenAI(
                base_url=base_url, api_key=api_key, timeout=request_timeout_s
            )

    async def complete(
        self,
        *,
        model: str,
        profile: ProfileConfig,
        messages: list[Message],
        tools: list[Tool],
    ) -> Message:
        if profile.tool_call_style != "native_json":
            raise NotImplementedError(
                f"tool_call_style={profile.tool_call_style!r} not yet implemented. "
                "Only 'native_json' is wired up. Add a parser before using this profile."
            )

        api_messages = [_to_openai_message(m, profile) for m in messages]
        api_tools = [_tool_to_openai(t) for t in tools]

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": api_messages,
            "tools": api_tools,
            "temperature": profile.temperature,
            "max_completion_tokens": profile.max_completion_tokens,
        }
        if profile.stop_tokens:
            kwargs["stop"] = profile.stop_tokens

        try:
            resp = await self._client.chat.completions.create(**kwargs)
        except openai.APIError as exc:
            raise ProviderError(f"inference server error: {exc}") from exc

        if not resp.choices:
            raise ProviderError("inference server returned no choices")
        choice = resp.choices[0]
        msg = _from_openai_message(choice.message)
        # Capture token usage if the server reported it.
        if resp.usage is not None:
            msg.usage = resp.usage.model_dump(exclude_none=True)
        # llama.cpp's chat-completions endpoint adds a non-standard
        # `timings` field with prompt_ms / predicted_ms. The openai SDK
        # passes unknown fields through via `model_extra`.
        extras = getattr(resp, "model_extra", None) or {}
        timings = extras.get("timings") if isinstance(extras, dict) else None
        if timings is None:
            timings = getattr(resp, "timings", None)
        if timings is not None:
            # Ensure JSON-serialisable (could be a pydantic object).
            if hasattr(timings, "model_dump"):
                timings = timings.model_dump(exclude_none=True)
            msg.timings = timings
        return msg


def _to_openai_message(m: Message, profile: ProfileConfig) -> dict[str, Any]:
    """Translate our `Message` → the dict shape the OpenAI SDK expects."""
    if m.role == "system":
        content = (m.content or "") + (
            ("\n\n" + profile.system_prompt_extra) if profile.system_prompt_extra else ""
        )
        return {"role": "system", "content": content}
    if m.role == "user":
        return {"role": "user", "content": m.content or ""}
    if m.role == "tool":
        if m.tool_call_id is None:
            raise ProviderError("tool message missing tool_call_id")
        return {
            "role": "tool",
            "tool_call_id": m.tool_call_id,
            "content": m.content or "",
        }
    if m.role == "assistant":
        out: dict[str, Any] = {"role": "assistant"}
        if m.content is not None:
            out["content"] = m.content
        if m.tool_calls:
            out["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments),
                    },
                }
                for tc in m.tool_calls
            ]
        return out
    raise ProviderError(f"unknown role: {m.role}")


def _tool_to_openai(t: Tool) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": t.name,
            "description": t.description,
            "parameters": t.parameters_schema,
        },
    }


def _from_openai_message(msg: Any) -> Message:
    """Translate an OpenAI ChatCompletionMessage back into our `Message`.

    Defensive: local-inference servers occasionally return `tool_calls=[]`
    instead of `None`, or `arguments` as already-parsed objects. Handle both.
    """
    tool_calls: list[ToolCallRequest] = []
    raw_calls = getattr(msg, "tool_calls", None) or []
    for tc in raw_calls:
        # The SDK gives us pydantic-style attribute access; some local servers
        # send dict-shaped responses that the SDK still parses into the same
        # object, but be tolerant.
        tc_id = _attr(tc, "id")
        fn = _attr(tc, "function")
        name = _attr(fn, "name")
        raw_args = _attr(fn, "arguments")
        try:
            parsed = raw_args if isinstance(raw_args, dict) else json.loads(raw_args or "{}")
        except json.JSONDecodeError as exc:
            raise ProviderError(
                f"tool call {name!r} had non-JSON arguments: {raw_args!r}"
            ) from exc
        if not isinstance(parsed, dict):
            raise ProviderError(
                f"tool call {name!r} arguments must be an object, got {type(parsed).__name__}"
            )
        tool_calls.append(ToolCallRequest(id=tc_id, name=name, arguments=parsed))

    return Message(
        role="assistant",
        content=getattr(msg, "content", None),
        tool_calls=tool_calls,
    )


def _attr(obj: Any, name: str) -> Any:
    """`obj.name` if it's an object, else `obj[name]` if it's a dict."""
    if hasattr(obj, name):
        return getattr(obj, name)
    if isinstance(obj, dict):
        return obj.get(name)
    raise ProviderError(f"cannot read {name!r} from {type(obj).__name__}")
