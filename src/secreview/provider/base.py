"""Provider Protocol — the harness's view of any LLM backend.

A `Provider` takes our internal `Message` list + tool definitions + a profile,
and returns the next assistant message. Provider implementations are
responsible for translating to/from whatever wire format the underlying
inference server speaks. The agent loop never sees that translation.
"""

from __future__ import annotations

from typing import Protocol

from ..models import Message, ProfileConfig
from ..tools.base import Tool


class Provider(Protocol):
    async def complete(
        self,
        *,
        model: str,
        profile: ProfileConfig,
        messages: list[Message],
        tools: list[Tool],
    ) -> Message:
        """Return exactly one assistant Message (with or without tool_calls)."""
        ...


class ProviderError(Exception):
    """Raised when the inference server returned a response we can't parse.

    Distinct from `ToolError`: a `ToolError` is something to feed back to the
    model; a `ProviderError` is an infrastructure problem the loop reports up.
    """
