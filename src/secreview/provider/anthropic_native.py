"""Anthropic-native provider.

Translates our internal `Message`/`Tool`/`ToolCallRequest` types to the
Anthropic Messages API wire format and back. Built on the official `anthropic`
Python SDK, which uses httpx under the hood — so the same network egress
guard (`AllowlistTransport`) the OpenAI provider uses works here unchanged.

Key wire-format differences from the OpenAI-compat path:
- The system prompt is a SEPARATE top-level parameter, not a message.
- Tool calls live as `tool_use` content blocks inside assistant messages.
- Tool results live as `tool_result` content blocks inside USER messages
  (there is no "tool" role).
- Tool definitions use `input_schema`, not `parameters`.
- Adaptive thinking and effort are configured via dedicated request fields.

Prompt caching: we attach a `cache_control: {type: "ephemeral"}` breakpoint
on the last system block when the profile asks for it (the default). Render
order is tools → system → messages, so this caches BOTH tools and system
together — which is exactly what we want, because both are identical across
every turn within a stage and across every proofreader call. The varying
user message lives after the breakpoint and stays uncached.
"""

from __future__ import annotations

import json
import os
from typing import Any

import anthropic

from ..models import Message, ProfileConfig, ToolCallRequest
from ..tools.base import Tool
from .base import ProviderError
from .network_guard import guarded_async_client


class AnthropicProvider:
    """Adapter over `anthropic.AsyncAnthropic`. Only `anthropic_native` tool-call
    style is supported; passing anything else raises NotImplementedError so a
    mis-tagged profile fails loudly."""

    DEFAULT_BASE_URL = "https://api.anthropic.com"

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        api_key_env: str = "ANTHROPIC_API_KEY",
        strict_local: bool = True,
        request_timeout_s: float = 600.0,
        client: anthropic.AsyncAnthropic | None = None,
    ) -> None:
        if client is not None:
            self._client = client
            return

        # Resolve API key precedence: explicit > env var named in config > None
        # (SDK falls back to ANTHROPIC_API_KEY itself, but we resolve here so
        # the failure mode is a clear ProviderError, not an SDK panic).
        resolved_key = api_key or os.environ.get(api_key_env)
        if not resolved_key:
            raise ProviderError(
                f"Anthropic API key not found. Set the {api_key_env!r} environment "
                f"variable, or set `inference.api_key` in secreview.toml."
            )

        effective_base = base_url or self.DEFAULT_BASE_URL
        kwargs: dict[str, Any] = {
            "base_url": effective_base,
            "api_key": resolved_key,
            "timeout": request_timeout_s,
        }
        if strict_local:
            kwargs["http_client"] = guarded_async_client(effective_base)
        self._client = anthropic.AsyncAnthropic(**kwargs)

    async def complete(
        self,
        *,
        model: str,
        profile: ProfileConfig,
        messages: list[Message],
        tools: list[Tool],
    ) -> Message:
        if profile.tool_call_style != "anthropic_native":
            raise NotImplementedError(
                f"AnthropicProvider only supports tool_call_style='anthropic_native', "
                f"got {profile.tool_call_style!r}. Use a different profile or provider."
            )

        system_text, api_messages = _to_anthropic_messages(messages, profile)
        system_param = _system_with_caching(system_text, profile)
        api_tools = [_tool_to_anthropic(t) for t in tools]

        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": profile.max_completion_tokens,
            "system": system_param,
            "messages": api_messages,
            "tools": api_tools,
        }
        # Anthropic API: temperature is optional. Omit if 0 to avoid Opus 4.7's
        # 400 on sampling params (4.7 removed temperature/top_p/top_k entirely).
        if profile.temperature and profile.temperature > 0:
            kwargs["temperature"] = profile.temperature
        if profile.stop_tokens:
            kwargs["stop_sequences"] = profile.stop_tokens
        if profile.anthropic_adaptive_thinking:
            kwargs["thinking"] = {"type": "adaptive"}
        if profile.anthropic_effort is not None:
            kwargs["output_config"] = {"effort": profile.anthropic_effort}

        try:
            resp = await self._client.messages.create(**kwargs)
        except anthropic.APIError as exc:
            raise ProviderError(f"Anthropic API error: {exc}") from exc

        msg = _from_anthropic_response(resp)
        # Anthropic returns usage with input_tokens, output_tokens, and
        # (when caching is in play) cache_creation_input_tokens and
        # cache_read_input_tokens. Capture all of them.
        usage = getattr(resp, "usage", None)
        if usage is not None:
            if hasattr(usage, "model_dump"):
                msg.usage = usage.model_dump(exclude_none=True)
            elif isinstance(usage, dict):
                msg.usage = dict(usage)
        # Anthropic does not expose request-side timing; leave timings None.
        return msg


# ----------------------------- request translation ----------------------------- #


def _to_anthropic_messages(
    messages: list[Message], profile: ProfileConfig
) -> tuple[str, list[dict[str, Any]]]:
    """Translate our message list into (system_text, api_messages).

    - System messages are concatenated into the system param.
    - User and assistant messages keep their roles.
    - Tool-result messages become `tool_result` content blocks inside a user
      message (Anthropic has no "tool" role). Consecutive tool messages are
      merged into ONE user message, matching what the model expects after a
      parallel tool_use turn.
    """
    system_parts: list[str] = []
    if profile.system_prompt_extra:
        system_parts.append(profile.system_prompt_extra.strip())

    api_messages: list[dict[str, Any]] = []

    # Buffer for consecutive tool-result messages so we can merge them.
    pending_tool_results: list[dict[str, Any]] = []

    def flush_tool_results() -> None:
        if pending_tool_results:
            api_messages.append({"role": "user", "content": list(pending_tool_results)})
            pending_tool_results.clear()

    for msg in messages:
        if msg.role == "system":
            flush_tool_results()
            if msg.content:
                system_parts.append(msg.content)
            continue

        if msg.role == "tool":
            if msg.tool_call_id is None:
                raise ProviderError("tool message missing tool_call_id")
            # is_error is signalled by content starting with "ERROR:" — keep
            # the convention from the loop, expose it to the model via the
            # standard `is_error` flag too.
            content = msg.content or ""
            block: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": msg.tool_call_id,
                "content": content,
            }
            if content.startswith("ERROR:"):
                block["is_error"] = True
            pending_tool_results.append(block)
            continue

        # user / assistant: flush any pending tool-result buffer first.
        flush_tool_results()

        if msg.role == "user":
            api_messages.append({"role": "user", "content": msg.content or ""})
            continue

        if msg.role == "assistant":
            blocks: list[dict[str, Any]] = []
            if msg.content:
                blocks.append({"type": "text", "text": msg.content})
            for tc in msg.tool_calls:
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.name,
                        "input": tc.arguments,
                    }
                )
            # If both content and tool_calls are empty, Anthropic still wants
            # SOME content block. Skip the assistant message — empty turns
            # shouldn't be in the history anyway.
            if blocks:
                api_messages.append({"role": "assistant", "content": blocks})
            continue

        raise ProviderError(f"unknown role: {msg.role}")

    flush_tool_results()
    system_text = "\n\n".join(s for s in system_parts if s)
    return system_text, api_messages


def _system_with_caching(system_text: str, profile: ProfileConfig) -> Any:
    """Attach `cache_control: {ephemeral}` to the system block so tools+system
    are prefix-cached together. Profile flag lets you disable it (e.g. for
    debugging — cache hits hide whether a request is actually being sent)."""
    if not system_text:
        return anthropic.NOT_GIVEN
    block: dict[str, Any] = {"type": "text", "text": system_text}
    if profile.anthropic_cache_system:
        block["cache_control"] = {"type": "ephemeral"}
    return [block]


def _tool_to_anthropic(t: Tool) -> dict[str, Any]:
    """Anthropic uses `input_schema` instead of `parameters`."""
    return {
        "name": t.name,
        "description": t.description,
        "input_schema": t.parameters_schema,
    }


# ----------------------------- response translation ----------------------------- #


def _from_anthropic_response(resp: Any) -> Message:
    """Translate an Anthropic Message response into our Message type.

    Content is a list of typed blocks: text / tool_use / thinking. We
    concatenate text into Message.content and collect tool_use blocks into
    Message.tool_calls. Thinking blocks are silently dropped — we don't
    surface reasoning to the user (the loop only cares about actions).
    """
    text_parts: list[str] = []
    tool_calls: list[ToolCallRequest] = []

    for block in getattr(resp, "content", None) or []:
        btype = _attr(block, "type")
        if btype == "text":
            text = _attr(block, "text") or ""
            if text:
                text_parts.append(text)
        elif btype == "tool_use":
            tc_id = _attr(block, "id")
            name = _attr(block, "name")
            raw_input = _attr(block, "input")
            # The SDK parses `input` into a dict for us. Be defensive
            # anyway — some intermediaries (proxies, older versions) deliver
            # it as a JSON string.
            if isinstance(raw_input, str):
                try:
                    raw_input = json.loads(raw_input or "{}")
                except json.JSONDecodeError as exc:
                    raise ProviderError(
                        f"tool call {name!r} had non-JSON arguments: {raw_input!r}"
                    ) from exc
            if not isinstance(raw_input, dict):
                raise ProviderError(
                    f"tool call {name!r} input must be an object, got "
                    f"{type(raw_input).__name__}"
                )
            tool_calls.append(ToolCallRequest(id=tc_id, name=name, arguments=raw_input))
        elif btype == "thinking":
            # Skip — we don't echo reasoning into the harness conversation.
            # The loop only consumes text + tool_calls.
            continue
        # Unknown block types (future-proofing): skip silently.

    content = "\n".join(text_parts) if text_parts else None
    return Message(role="assistant", content=content, tool_calls=tool_calls)


def _attr(obj: Any, name: str) -> Any:
    if hasattr(obj, name):
        return getattr(obj, name)
    if isinstance(obj, dict):
        return obj.get(name)
    return None
