"""Tier 2 replay tests (`pytest -m replay`).

Each test loads a recorded transcript from `tests/fixtures/transcripts/`
and re-drives the harness through it via `ReplayProvider`. The recording
captures every assistant response a real model produced during a smoke
run; replay asserts the harness still:

- consumes the recorded responses in the same order (no over- or under-call),
- ends up with the same findings,
- assigns the same proofread verdicts.

A failure here means something in `loop`, `pipeline`, or one of the tools
changed in a way the model-coupled run would notice. That's exactly the
kind of regression unit tests with mocked providers miss.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from secreview.models import ProfileConfig
from secreview.pipeline import Recipe, run_review
from secreview.provider import ReplayProvider

_TRANSCRIPTS = Path(__file__).parent / "fixtures" / "transcripts"


def _discover_transcripts() -> list[tuple[str, Path]]:
    """Yield (id, path) for every recorded transcript on disk."""
    out: list[tuple[str, Path]] = []
    if not _TRANSCRIPTS.is_dir():
        return out
    for model_dir in sorted(_TRANSCRIPTS.iterdir()):
        if not model_dir.is_dir():
            continue
        for scenario in sorted(model_dir.glob("*.json")):
            out.append((f"{model_dir.name}/{scenario.stem}", scenario))
    return out


_ALL_TRANSCRIPTS = _discover_transcripts()


@pytest.mark.replay
@pytest.mark.parametrize(
    "transcript_path",
    [p for _, p in _ALL_TRANSCRIPTS],
    ids=[name for name, _ in _ALL_TRANSCRIPTS],
)
async def test_replay_matches_recorded_findings(
    transcript_path: Path, tmp_path: Path, fixture_repo: Path
) -> None:
    transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
    expected_findings = transcript["expected_findings"]
    meta = transcript["metadata"]

    # Copy the fixture repo into tmp so the hash-staleness gate works on the
    # exact bytes that were on disk at record time (this fixture is committed
    # immutable, so the copy isn't strictly needed — defensive belt+braces).
    repo = tmp_path / "repo"
    shutil.copytree(fixture_repo, repo)

    provider = ReplayProvider(transcript["calls"])
    profile = ProfileConfig(name=meta["profile"], tool_call_style="native_json")

    findings = await run_review(
        repo_root=repo,
        provider=provider,
        reviewer_model=meta["model"],
        reviewer_profile=profile,
        proofreader_model=meta["model"],
        proofreader_profile=profile,
        reviewer_recipe=_replay_recipe("reviewer", meta["reviewer_budget"]),
        proofreader_recipe=_replay_recipe("proofreader", meta["proofreader_budget"]),
    )

    # All recorded responses must have been consumed — neither over nor under.
    assert provider.exhausted, (
        f"replayed only {len(transcript['calls']) - provider.calls_remaining} "
        f"of {len(transcript['calls'])} recorded turns "
        "— harness took fewer turns than recorded (loop changed shape?)"
    )

    # Same finding count, same identifying fields, same verdicts.
    assert len(findings) == len(expected_findings), (
        f"{len(findings)} findings vs {len(expected_findings)} recorded"
    )
    for got, want in zip(findings, expected_findings):
        assert got.path == want["path"], (got.path, want["path"])
        assert got.kind == want["kind"], (got.kind, want["kind"])
        assert got.line_start == want["line_start"], got
        assert got.line_end == want["line_end"], got
        assert got.proofread_verdict == want["proofread_verdict"], got


def _replay_recipe(name: str, turn_budget: int) -> Recipe:
    from secreview.pipeline import _default_recipe  # noqa: PLC0415

    base = _default_recipe(name)
    return Recipe(
        name=base.name,
        system_prompt=base.system_prompt,
        user_prompt_template=base.user_prompt_template,
        turn_budget=turn_budget,
    )


@pytest.mark.replay
def test_at_least_one_transcript_exists() -> None:
    """If this trips, the recording pipeline broke or transcripts got deleted."""
    assert _ALL_TRANSCRIPTS, (
        "no recorded transcripts found under tests/fixtures/transcripts/. "
        "Run `uv run python -m secreview.dev.record_transcripts ...` to record one."
    )
