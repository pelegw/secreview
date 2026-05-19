"""The agent loop.

One function: drive a provider in a tool-use loop until either:
- the model emits an assistant message with no tool calls (it's done), or
- we hit the turn budget, or
- the provider raises a `ProviderError` we can't recover from, or
- the model loops on the same tool-call args repeatedly (loop guard).

Tool errors (`ToolError`) are recoverable — they get fed back to the model as
a tool-result message with `is_error=True`, and the loop continues. The model
typically tries something else.

Loop guards are critical for production use against arbitrary-large repos:
a model that gets stuck re-reading the same file or re-recording the same
finding will burn its turn budget for nothing. We detect identical
`(tool_name, args)` repeats and bail out early.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any

from .models import LoopResult, Message
from .provider.base import Provider, ProviderError
from .tools.base import Tool, ToolError

Progress = Callable[[str], None]

# Loop-guard threshold: after this many identical (tool, args) calls within
# a single agent loop, we declare a runaway loop and terminate the section.
# 3 is generous enough to allow occasional re-checks but tight enough to
# stop runaway repetition early.
_LOOP_DUPLICATE_THRESHOLD = 3


async def run_loop(
    *,
    provider: Provider,
    model: str,
    profile: Any,  # ProfileConfig; Any here only to avoid an import cycle in mypy
    tools: list[Tool],
    initial_messages: list[Message],
    turn_budget: int = 30,
    progress: Progress | None = None,
) -> tuple[list[Message], LoopResult]:
    """Drive the model through up to `turn_budget` tool-use turns.

    Returns the full transcript (`messages`) and a `LoopResult` describing how
    we stopped. The findings live in whichever sink was bound to the
    RecordFinding tool — the caller owns that list and reads it after.
    """
    messages: list[Message] = list(initial_messages)
    tool_map: dict[str, Tool] = {t.name: t for t in tools}
    findings_sink = _findings_sink_from(tools)
    # Per-section repetition counter — same key counted across all turns.
    repeat_counts: dict[tuple[str, str], int] = {}

    def emit(s: str) -> None:
        if progress is not None:
            progress(s)

    for turn in range(turn_budget):
        try:
            assistant = await provider.complete(
                model=model,
                profile=profile,
                messages=messages,
                tools=tools,
            )
        except ProviderError as exc:
            emit(f"[turn {turn + 1}] provider error: {exc}")
            return messages, LoopResult(
                findings=list(findings_sink),
                turns_used=turn,
                stop_reason="error",
                error=str(exc),
            )

        messages.append(assistant)
        if not assistant.tool_calls:
            emit(f"[turn {turn + 1}] done (no tool calls)")
            return messages, LoopResult(
                findings=list(findings_sink),
                turns_used=turn + 1,
                stop_reason="no_more_tool_calls",
            )

        emit(
            f"[turn {turn + 1}] {len(assistant.tool_calls)} tool call(s): "
            + ", ".join(tc.name for tc in assistant.tool_calls)
        )

        # Loop guard: check whether the model is repeating identical calls.
        # If so, we either feed back a warning (early stage) or terminate
        # (after the threshold).
        loop_runaway = _detect_runaway(assistant.tool_calls, repeat_counts)
        if loop_runaway is not None:
            emit(f"[turn {turn + 1}] loop detected: {loop_runaway} — terminating section")
            return messages, LoopResult(
                findings=list(findings_sink),
                turns_used=turn + 1,
                stop_reason="error",
                error=f"runaway loop on tool call: {loop_runaway}",
            )

        results = await asyncio.gather(
            *(_exec_one(tc, tool_map) for tc in assistant.tool_calls)
        )
        messages.extend(results)

        # If a terminator tool (e.g. submit_verdict) ran successfully, exit
        # the loop — even if other tool calls came alongside it. We treat
        # any non-error tool result for a terminator-flagged tool as success.
        terminator_fired = any(
            (tool := tool_map.get(tc.name)) is not None
            and tool.is_terminator
            and not _was_error(result_msg)
            for tc, result_msg in zip(assistant.tool_calls, results)
        )
        if terminator_fired:
            emit(f"[turn {turn + 1}] terminator tool fired, exiting loop")
            return messages, LoopResult(
                findings=list(findings_sink),
                turns_used=turn + 1,
                stop_reason="no_more_tool_calls",
            )

    emit(f"budget of {turn_budget} turns exhausted")
    return messages, LoopResult(
        findings=list(findings_sink),
        turns_used=turn_budget,
        stop_reason="budget_exhausted",
    )


async def _exec_one(tc: Any, tool_map: dict[str, Tool]) -> Message:
    """Execute one tool call. Always returns a `Message` (role='tool').

    Tool errors and bad-argument errors become content of the tool result so
    the model can recover. Unhandled exceptions propagate — they're bugs.
    """
    tool = tool_map.get(tc.name)
    if tool is None:
        return Message(
            role="tool",
            tool_call_id=tc.id,
            content=(
                f"ERROR: unknown tool {tc.name!r}. "
                f"Available: {sorted(tool_map)}"
            ),
        )
    try:
        text = await tool.call(**tc.arguments)
    except ToolError as exc:
        return Message(
            role="tool",
            tool_call_id=tc.id,
            content=f"ERROR: {exc}",
        )
    except TypeError as exc:
        # Wrong/missing kwargs. Tell the model what schema is.
        return Message(
            role="tool",
            tool_call_id=tc.id,
            content=(
                f"ERROR: bad arguments for {tc.name!r}: {exc}. "
                f"Schema: {tool.parameters_schema}"
            ),
        )
    return Message(role="tool", tool_call_id=tc.id, content=text)


def _was_error(result_msg: Message) -> bool:
    """A tool-result Message we emitted is 'an error' iff its content starts
    with our ERROR prefix. Keep this in sync with _exec_one above."""
    return (result_msg.content or "").startswith("ERROR:")


def _detect_runaway(
    tool_calls: list[Any], repeat_counts: dict[tuple[str, str], int]
) -> str | None:
    """Increment the per-(tool, args) repeat counter and return the
    triggering tool description if any has crossed the threshold."""
    for tc in tool_calls:
        try:
            args_canonical = json.dumps(tc.arguments, sort_keys=True, default=str)
        except (TypeError, ValueError):
            args_canonical = str(tc.arguments)
        key = (tc.name, args_canonical)
        repeat_counts[key] = repeat_counts.get(key, 0) + 1
        if repeat_counts[key] >= _LOOP_DUPLICATE_THRESHOLD:
            arg_preview = args_canonical[:120] + ("..." if len(args_canonical) > 120 else "")
            return f"{tc.name}({arg_preview}) x{repeat_counts[key]}"
    return None


def _findings_sink_from(tools: list[Tool]) -> list:
    """The RecordFinding tool, if present, holds a reference to a sink list.
    Return that list (so we can snapshot findings into LoopResult)."""
    for t in tools:
        sink = getattr(t, "sink", None)
        if isinstance(sink, list):
            return sink
    return []
