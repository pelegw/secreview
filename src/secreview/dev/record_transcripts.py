"""Record a real-model transcript suitable for replay testing.

Runs the full pipeline against the fixture repo using a live inference
server, captures every assistant response, and writes the result to
`tests/fixtures/transcripts/<model>/<scenario>.json`.

Usage:

    uv run python -m secreview.dev.record_transcripts \\
        --base-url http://localhost:8080/v1 \\
        --model qwen3.6-35b-a3b \\
        --profile qwen3.6 \\
        --scenario smoke
"""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

from .. import __version__
from ..pipeline import Recipe, run_review
from ..provider import OpenAICompatProvider, load_profile
from .recording import RecordingProvider

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
_FIXTURE = _REPO_ROOT / "tests" / "fixtures" / "repo"
_TRANSCRIPTS_ROOT = _REPO_ROOT / "tests" / "fixtures" / "transcripts"


async def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://localhost:8080/v1")
    p.add_argument("--model", required=True)
    p.add_argument("--profile", required=True)
    p.add_argument(
        "--scenario",
        default="smoke",
        help="Identifies this run within the model's transcript dir.",
    )
    p.add_argument("--reviewer-budget", type=int, default=15)
    p.add_argument("--proofreader-budget", type=int, default=10)
    args = p.parse_args(argv)

    inner = OpenAICompatProvider(base_url=args.base_url, api_key="local")
    recorder = RecordingProvider(inner)
    profile = load_profile(args.profile)

    print(f"recording transcript: model={args.model} scenario={args.scenario}")
    print(f"repo: {_FIXTURE}")
    findings = await run_review(
        repo_root=_FIXTURE,
        provider=recorder,
        reviewer_model=args.model,
        reviewer_profile=profile,
        proofreader_model=args.model,
        proofreader_profile=profile,
        reviewer_recipe=_shipped_recipe("reviewer", args.reviewer_budget),
        proofreader_recipe=_shipped_recipe("proofreader", args.proofreader_budget),
        progress=lambda s: print(s, flush=True),
    )

    out_dir = _TRANSCRIPTS_ROOT / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.scenario}.json"

    transcript = {
        "metadata": {
            "model": args.model,
            "profile": args.profile,
            "scenario": args.scenario,
            "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "harness_version": __version__,
            "reviewer_budget": args.reviewer_budget,
            "proofreader_budget": args.proofreader_budget,
        },
        "calls": recorder.records,
        "expected_findings": [
            {
                "path": f.path,
                "line_start": f.line_start,
                "line_end": f.line_end,
                "kind": f.kind,
                "severity": f.severity.value,
                "proofread_verdict": f.proofread_verdict,
            }
            for f in findings
        ],
    }
    out_path.write_text(json.dumps(transcript, indent=2), encoding="utf-8")
    print(f"\nwrote {len(recorder.records)} provider responses → {out_path}")
    print(f"final findings: {len(findings)}")
    return 0


def _shipped_recipe(name: str, turn_budget: int) -> Recipe:
    from ..pipeline import _default_recipe  # noqa: PLC0415

    base = _default_recipe(name)
    return Recipe(
        name=base.name,
        system_prompt=base.system_prompt,
        user_prompt_template=base.user_prompt_template,
        turn_budget=turn_budget,
    )


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
