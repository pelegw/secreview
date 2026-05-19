"""RecordingProvider — wraps any Provider, saves the assistant responses to disk.

Used by `dev.record_transcripts` to capture a real-model run as a fixture
that the replay tests then re-execute through the harness. Not part of the
production package surface.
"""

from __future__ import annotations

from typing import Any

from ..models import Message
from ..provider.base import Provider


class RecordingProvider:
    """Pass-through provider that snapshots each call's response."""

    def __init__(self, inner: Provider) -> None:
        self._inner = inner
        self.records: list[dict[str, Any]] = []

    async def complete(self, **kwargs: Any) -> Message:
        resp = await self._inner.complete(**kwargs)
        self.records.append(
            {
                "index": len(self.records),
                "model": kwargs.get("model"),
                # Capture only what's needed to replay: the assistant message.
                # We deliberately do NOT record the request side — the
                # replayer's harness reconstructs it deterministically from
                # the fixture repo state + recipes + earlier responses.
                "response": resp.model_dump(mode="json"),
            }
        )
        return resp
