"""End-to-end test that scope flows from config/pipeline through every tool.

The reviewer is scripted to attempt operations on an excluded path; we
assert each one comes back as a tool error visible to the model. The
proofreader stage is also scoped — recording a finding outside scope
should fail before the proofreader is even invoked.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest

from secreview.models import Message, ProfileConfig, ToolCallRequest
from secreview.pipeline import run_review
from secreview.scope import Scope

_PROFILE = ProfileConfig(name="t", tool_call_style="native_json")


class ScriptedProvider:
    def __init__(self, responses: list[Message]) -> None:
        self._responses = list(responses)
        self.call_count = 0
        self.seen_messages: list[list[Message]] = []

    async def complete(self, **kwargs: Any) -> Message:
        self.call_count += 1
        self.seen_messages.append(list(kwargs["messages"]))
        if not self._responses:
            raise AssertionError(f"ScriptedProvider exhausted at call #{self.call_count}")
        return self._responses.pop(0)


def _call(name: str, args: dict[str, Any], id_: str = "c1") -> Message:
    return Message(
        role="assistant",
        content=None,
        tool_calls=[ToolCallRequest(id=id_, name=name, arguments=args)],
    )


def _text(t: str) -> Message:
    return Message(role="assistant", content=t)


@pytest.fixture
def tmp_repo(tmp_path: Path, fixture_repo: Path) -> Path:
    dst = tmp_path / "repo"
    shutil.copytree(fixture_repo, dst)
    return dst


async def test_reviewer_cannot_read_excluded_path(tmp_repo: Path) -> None:
    """Model asks to read db.py, but it's excluded → error visible in next
    user-side message → reviewer recovers by stopping."""
    provider = ScriptedProvider(
        [
            _call("read_file", {"path": "db.py"}),
            _text("oh, excluded — done"),
        ]
    )
    findings = await run_review(
        repo_root=tmp_repo,
        provider=provider,
        reviewer_model="r",
        reviewer_profile=_PROFILE,
        proofreader_model="p",
        proofreader_profile=_PROFILE,
        scope=Scope.from_patterns(exclude=["db.py"]),
    )
    assert findings == []
    # Inspect the second call: the messages should now include a tool error
    # message about scope. (seen_messages[1] is the messages list at call #2.)
    tool_results = [
        m for m in provider.seen_messages[1] if m.role == "tool"
    ]
    assert len(tool_results) == 1
    assert "out of configured scope" in tool_results[0].content


async def test_reviewer_cannot_record_finding_in_excluded_path(tmp_repo: Path) -> None:
    """Even if the model is mistaken about scope, record_finding rejects."""
    provider = ScriptedProvider(
        [
            _call(
                "record_finding",
                {
                    "path": "db.py",
                    "line_start": 14,
                    "line_end": 19,
                    "severity": "high",
                    "kind": "sql-injection",
                    "title": "t",
                    "description": "d",
                },
            ),
            _text("done"),
        ]
    )
    findings = await run_review(
        repo_root=tmp_repo,
        provider=provider,
        reviewer_model="r",
        reviewer_profile=_PROFILE,
        proofreader_model="p",
        proofreader_profile=_PROFILE,
        scope=Scope.from_patterns(exclude=["db.py"]),
    )
    assert findings == []
    tool_results = [
        m for m in provider.seen_messages[1] if m.role == "tool"
    ]
    assert "out of configured scope" in tool_results[0].content


async def test_scope_summary_appears_in_user_prompt(tmp_repo: Path) -> None:
    """Sanity: the scope's include/exclude lists appear in the user prompt
    template substitution so the model knows what's in bounds."""
    provider = ScriptedProvider([_text("done")])
    await run_review(
        repo_root=tmp_repo,
        provider=provider,
        reviewer_model="r",
        reviewer_profile=_PROFILE,
        proofreader_model="p",
        proofreader_profile=_PROFILE,
        scope=Scope.from_patterns(include=["**/*.py"], exclude=["tests/**"]),
    )
    user_msg = provider.seen_messages[0][1]  # [system, user]
    assert user_msg.role == "user"
    assert "**/*.py" in user_msg.content
    assert "tests/**" in user_msg.content
