"""ReplayProvider — yields pre-recorded Message responses in order.

Used by `pytest -m replay` to drive the harness through a captured real-model
run without ever touching the network. If the harness has regressed (the
loop, the provider parser, a tool's output shape), the replayed call counts
or final findings will drift from the recorded expectations.
"""

from __future__ import annotations

from typing import Any

from ..models import Message
from .base import ProviderError


class ReplayProvider:
    """Returns the next recorded assistant Message on each call.

    The recording is a list of dicts with shape `{"index": int,
    "response": <Message.model_dump>}`. Out-of-script calls raise a
    ProviderError so the harness exits gracefully — the test fixture
    treats this as a regression signal."""

    def __init__(self, recorded_calls: list[dict[str, Any]]) -> None:
        self._calls = list(recorded_calls)
        self._cursor = 0

    @property
    def exhausted(self) -> bool:
        return self._cursor >= len(self._calls)

    @property
    def calls_remaining(self) -> int:
        return len(self._calls) - self._cursor

    async def complete(self, **_kwargs: Any) -> Message:
        if self.exhausted:
            raise ProviderError(
                f"ReplayProvider exhausted at call #{self._cursor}; "
                "the harness asked for more turns than were recorded — "
                "likely a regression in loop/pipeline behavior."
            )
        record = self._calls[self._cursor]
        self._cursor += 1
        return Message.model_validate(record["response"])
