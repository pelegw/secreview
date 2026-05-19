"""Pipeline (reviewer → proofreader) tests.

Each test scripts the provider for *both* stages. Stage 1 (reviewer) responses
come first, followed by stage 2 (proofreader) responses, one batch per finding.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Callable

import pytest

from secreview.models import Message, ProfileConfig, Severity, ToolCallRequest
from secreview.pipeline import kept_findings, load_recipe, run_review

_REVIEWER_PROFILE = ProfileConfig(name="r", tool_call_style="native_json")
_PROOFREADER_PROFILE = ProfileConfig(name="p", tool_call_style="native_json")


def _assistant_text(text: str) -> Message:
    return Message(role="assistant", content=text)


def _assistant_call(name: str, args: dict[str, Any], id_: str = "c1") -> Message:
    return Message(
        role="assistant",
        content=None,
        tool_calls=[ToolCallRequest(id=id_, name=name, arguments=args)],
    )


class ScriptedProvider:
    """Queue of responses + optional `on_call` hook for between-call effects."""

    def __init__(
        self,
        responses: list[Message],
        on_call: Callable[[int], None] | None = None,
    ) -> None:
        self._responses = list(responses)
        self.call_count = 0
        self.on_call = on_call

    async def complete(self, **_: Any) -> Message:
        self.call_count += 1
        if not self._responses:
            raise AssertionError(
                f"ScriptedProvider exhausted at call #{self.call_count}"
            )
        msg = self._responses.pop(0)
        if self.on_call is not None:
            self.on_call(self.call_count)
        return msg


@pytest.fixture
def tmp_repo(tmp_path: Path, fixture_repo: Path) -> Path:
    """Mutable copy of the docsapp fixture for tests that need to change files."""
    dst = tmp_path / "repo"
    shutil.copytree(fixture_repo, dst)
    return dst


def _record_db_sqli_call() -> Message:
    return _assistant_call(
        "record_finding",
        {
            "path": "db.py",
            "line_start": 14,
            "line_end": 19,
            "severity": "high",
            "kind": "sql-injection",
            "title": "SQLi via f-string",
            "description": "user input concatenated into a SELECT.",
        },
    )


# ----------------------------- happy paths ----------------------------- #


async def test_accept_path(tmp_repo: Path) -> None:
    provider = ScriptedProvider(
        [
            # Reviewer
            _record_db_sqli_call(),
            _assistant_text("done"),
            # Proofreader
            _assistant_call(
                "submit_verdict",
                {"verdict": "accept", "reason": "lines 14-19 confirm SQLi"},
            ),
            _assistant_text("done"),
        ]
    )
    findings = await run_review(
        repo_root=tmp_repo,
        provider=provider,
        reviewer_model="r",
        reviewer_profile=_REVIEWER_PROFILE,
        proofreader_model="p",
        proofreader_profile=_PROOFREADER_PROFILE,
    )
    assert len(findings) == 1
    [f] = findings
    assert f.proofread_verdict == "accept"
    assert "lines 14-19" in f.proofread_reason
    # `kept_findings` retains accepted ones unchanged.
    [k] = kept_findings(findings)
    assert k.severity == Severity.HIGH


async def test_reject_path(tmp_repo: Path) -> None:
    """Rubber-stamp regression: proofreader rejects a finding the reviewer
    raised but didn't have evidence for."""
    provider = ScriptedProvider(
        [
            _record_db_sqli_call(),
            _assistant_text("done"),
            _assistant_call(
                "submit_verdict",
                {"verdict": "reject", "reason": "lines 14-19 are parameterized"},
            ),
            _assistant_text("done"),
        ]
    )
    findings = await run_review(
        repo_root=tmp_repo,
        provider=provider,
        reviewer_model="r",
        reviewer_profile=_REVIEWER_PROFILE,
        proofreader_model="p",
        proofreader_profile=_PROOFREADER_PROFILE,
    )
    [f] = findings
    assert f.proofread_verdict == "reject"
    # Rejected findings drop out of `kept_findings`.
    assert kept_findings(findings) == []


async def test_downgrade_path(tmp_repo: Path) -> None:
    provider = ScriptedProvider(
        [
            _record_db_sqli_call(),
            _assistant_text("done"),
            _assistant_call(
                "submit_verdict",
                {
                    "verdict": "downgrade",
                    "reason": "exploitable but only by authenticated admin",
                    "downgraded_to": "low",
                },
            ),
            _assistant_text("done"),
        ]
    )
    findings = await run_review(
        repo_root=tmp_repo,
        provider=provider,
        reviewer_model="r",
        reviewer_profile=_REVIEWER_PROFILE,
        proofreader_model="p",
        proofreader_profile=_PROOFREADER_PROFILE,
    )
    [f] = findings
    assert f.proofread_verdict == "downgrade"
    assert f.proofread_downgraded_to == Severity.LOW
    # `kept_findings` applies the downgrade.
    [k] = kept_findings(findings)
    assert k.severity == Severity.LOW


# ----------------------------- hash-staleness gate ----------------------------- #


async def test_hash_mismatch_auto_rejects_without_invoking_proofreader(
    tmp_repo: Path,
) -> None:
    """Between reviewer recording and proofreader invocation, mutate the file.
    The pipeline must detect via sha256 and auto-reject — never asking the
    proofreader. We prove the latter by giving the provider zero proofreader
    responses; if the proofreader is invoked, ScriptedProvider raises."""
    db_path = tmp_repo / "db.py"

    def mutate(call_num: int) -> None:
        # The reviewer's last call is #2 ("done"); after that, the pipeline
        # transitions to staleness check + proofreader. Mutate the actual
        # cited lines (14-19) so the hash changes.
        if call_num == 2:
            lines = db_path.read_text(encoding="utf-8").splitlines()
            lines[15] = lines[15] + "  # touched"  # somewhere inside 14-19
            db_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    provider = ScriptedProvider(
        responses=[
            _record_db_sqli_call(),
            _assistant_text("done"),
            # No proofreader responses — if we get here, ScriptedProvider raises.
        ],
        on_call=mutate,
    )
    findings = await run_review(
        repo_root=tmp_repo,
        provider=provider,
        reviewer_model="r",
        reviewer_profile=_REVIEWER_PROFILE,
        proofreader_model="p",
        proofreader_profile=_PROOFREADER_PROFILE,
    )
    [f] = findings
    assert f.proofread_verdict == "reject"
    assert "hash mismatch" in f.proofread_reason
    # Proofreader was NOT called: total calls == 2 (reviewer turns only).
    assert provider.call_count == 2


async def test_unchanged_file_passes_hash_check(tmp_repo: Path) -> None:
    """Sanity-check the other side of the gate: when the file is untouched,
    the proofreader IS invoked."""
    provider = ScriptedProvider(
        [
            _record_db_sqli_call(),
            _assistant_text("done"),
            _assistant_call(
                "submit_verdict",
                {"verdict": "accept", "reason": "ok"},
            ),
            _assistant_text("done"),
        ]
    )
    await run_review(
        repo_root=tmp_repo,
        provider=provider,
        reviewer_model="r",
        reviewer_profile=_REVIEWER_PROFILE,
        proofreader_model="p",
        proofreader_profile=_PROOFREADER_PROFILE,
    )
    # 2 reviewer + 1 proofreader (proofreader exits after submit_verdict —
    # submit_verdict is a terminator, the trailing "done" is never reached).
    assert provider.call_count == 3


# ----------------------------- defensive defaults ----------------------------- #


async def test_proofreader_silent_is_auto_rejected(tmp_repo: Path) -> None:
    """If the proofreader exhausts its turn budget without calling
    submit_verdict, the finding is auto-rejected — conservative default."""
    provider = ScriptedProvider(
        [
            _record_db_sqli_call(),
            _assistant_text("done"),
            # Proofreader: just say done, never submit. (1 call, budget=15.)
            _assistant_text("hmm, complicated"),
        ]
    )
    findings = await run_review(
        repo_root=tmp_repo,
        provider=provider,
        reviewer_model="r",
        reviewer_profile=_REVIEWER_PROFILE,
        proofreader_model="p",
        proofreader_profile=_PROOFREADER_PROFILE,
    )
    [f] = findings
    assert f.proofread_verdict == "reject"
    assert "did not submit" in f.proofread_reason
    assert kept_findings(findings) == []


async def test_first_verdict_wins_loop_terminates(tmp_repo: Path) -> None:
    """`submit_verdict` is a terminator: the loop exits after the first
    successful call. A second submit_verdict in the script must never be
    consumed (proves the model can't re-litigate)."""
    provider = ScriptedProvider(
        [
            _record_db_sqli_call(),
            _assistant_text("done"),
            _assistant_call(
                "submit_verdict",
                {"verdict": "reject", "reason": "first call: false positive"},
            ),
            # This second submit_verdict must NEVER be reached. If it is,
            # the verdict here would override; we assert it isn't.
            _assistant_call(
                "submit_verdict",
                {"verdict": "accept", "reason": "should not be reached"},
            ),
        ]
    )
    findings = await run_review(
        repo_root=tmp_repo,
        provider=provider,
        reviewer_model="r",
        reviewer_profile=_REVIEWER_PROFILE,
        proofreader_model="p",
        proofreader_profile=_PROOFREADER_PROFILE,
    )
    [f] = findings
    assert f.proofread_verdict == "reject"
    # 2 reviewer + 1 proofreader (terminator fires, loop exits).
    assert provider.call_count == 3


# ----------------------------- multi-finding ----------------------------- #


async def test_multiple_findings_each_proofread(tmp_repo: Path) -> None:
    record_authz = _assistant_call(
        "record_finding",
        {
            "path": "auth.py",
            "line_start": 24,
            "line_end": 28,
            "severity": "high",
            "kind": "broken-authz",
            "title": "missing ownership check",
            "description": "can_edit_doc only verifies login.",
        },
        id_="c2",
    )
    provider = ScriptedProvider(
        [
            # Reviewer records two findings, then stops.
            _record_db_sqli_call(),
            record_authz,
            _assistant_text("done"),
            # Proofreader #1: accept.
            _assistant_call(
                "submit_verdict",
                {"verdict": "accept", "reason": "confirmed SQLi"},
            ),
            _assistant_text("done"),
            # Proofreader #2: reject.
            _assistant_call(
                "submit_verdict",
                {"verdict": "reject", "reason": "authz checked at the route layer"},
            ),
            _assistant_text("done"),
        ]
    )
    findings = await run_review(
        repo_root=tmp_repo,
        provider=provider,
        reviewer_model="r",
        reviewer_profile=_REVIEWER_PROFILE,
        proofreader_model="p",
        proofreader_profile=_PROOFREADER_PROFILE,
    )
    assert len(findings) == 2
    assert findings[0].proofread_verdict == "accept"
    assert findings[1].proofread_verdict == "reject"
    assert len(kept_findings(findings)) == 1


# ----------------------------- recipe loader ----------------------------- #


def test_load_recipe_round_trips(tmp_path: Path) -> None:
    yml = tmp_path / "r.yaml"
    yml.write_text(
        'name: test\nturn_budget: 7\nsystem_prompt: hello\nuser_prompt_template: hi {x}\n',
        encoding="utf-8",
    )
    r = load_recipe(yml)
    assert r.name == "test"
    assert r.turn_budget == 7
    assert r.user_prompt_template == "hi {x}"


def test_shipped_recipes_parse() -> None:
    """Smoke-check that the YAML files we ship with the package load."""
    from secreview.pipeline import _default_recipe  # noqa: PLC0415

    reviewer = _default_recipe("reviewer")
    proofreader = _default_recipe("proofreader")
    assert reviewer.name == "reviewer"
    assert proofreader.name == "proofreader"
    # The proofreader prompt templates against finding fields.
    assert "{path}" in proofreader.user_prompt_template
    assert "{evidence}" in proofreader.user_prompt_template
