"""Milestone 0 smoke test.

Drives the harness end-to-end against a real local LLM (default: llama.cpp
server on localhost:8080), counts well-formed tool calls / findings, and
checks precision+recall against the GROUND_TRUTH.md planted vulns.

Not part of the production package. Run with:
    uv run python scripts/smoke_test.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from secreview.models import Finding, Message, ProfileConfig
from secreview.pipeline import Recipe, kept_findings, run_review
from secreview.provider import OpenAICompatProvider, load_profile

_REPO_ROOT = Path(__file__).parent.parent
_FIXTURE = _REPO_ROOT / "tests" / "fixtures" / "repo"

# Ground truth from tests/fixtures/repo/GROUND_TRUTH.md.
GROUND_TRUTH = [
    {"path": "db.py", "kind": "sql-injection", "line_range": (14, 19)},
    {"path": "auth.py", "kind": "broken-authz", "line_range": (24, 28)},
    {"path": "config.py", "kind": "hardcoded-secret", "line_range": (7, 8)},
    {"path": "tools_export.py", "kind": "command-injection", "line_range": (8, 11)},
    {"path": "views_files.py", "kind": "path-traversal", "line_range": (9, 13)},
]


def _matches_ground_truth(f: Finding, gt: dict[str, Any]) -> bool:
    """Same file, overlapping line range, plausibly same kind."""
    if f.path != gt["path"]:
        return False
    gt_start, gt_end = gt["line_range"]
    if f.line_end < gt_start or f.line_start > gt_end:
        return False
    return _kind_compatible(f.kind, gt["kind"])


def _kind_compatible(reported: str, gt: str) -> bool:
    """Lenient match: 'sql-injection' / 'sqli' / 'sql_injection' all count."""
    norm = lambda s: s.lower().replace("_", "-").replace(" ", "-")
    return norm(gt) in norm(reported) or norm(reported) in norm(gt)


class _CountingProvider:
    """Wraps OpenAICompatProvider, counts tool-call shape stats per turn."""

    def __init__(self, inner: OpenAICompatProvider) -> None:
        self._inner = inner
        self.call_total = 0
        self.assistant_with_tool_calls = 0
        self.tool_calls_total = 0
        self.tool_calls_with_unknown_name = 0
        self.tool_calls_known: Counter[str] = Counter()
        self.turn_latencies_ms: list[float] = []
        self._known_tool_names: set[str] = set()

    def set_known_tools(self, names: set[str]) -> None:
        self._known_tool_names = names

    async def complete(self, *, model, profile, messages, tools) -> Message:
        self.call_total += 1
        self.set_known_tools({t.name for t in tools})
        t0 = time.perf_counter()
        out = await self._inner.complete(
            model=model, profile=profile, messages=messages, tools=tools
        )
        self.turn_latencies_ms.append((time.perf_counter() - t0) * 1000)
        if out.tool_calls:
            self.assistant_with_tool_calls += 1
            for tc in out.tool_calls:
                self.tool_calls_total += 1
                if tc.name in self._known_tool_names:
                    self.tool_calls_known[tc.name] += 1
                else:
                    self.tool_calls_with_unknown_name += 1
        return out


async def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://localhost:8080/v1")
    p.add_argument("--model", default="qwen3.6-35b-a3b")
    p.add_argument("--profile", default="qwen3.6")
    p.add_argument("--reviewer-budget", type=int, default=20)
    p.add_argument("--proofreader-budget", type=int, default=8)
    p.add_argument(
        "--transcript",
        type=Path,
        default=_REPO_ROOT / "scripts" / "smoke_transcript.json",
    )
    args = p.parse_args(argv)

    profile = load_profile(args.profile)
    inner = OpenAICompatProvider(base_url=args.base_url, api_key="local")
    counted = _CountingProvider(inner)

    reviewer_recipe = _shipped_recipe("reviewer", args.reviewer_budget)
    proofreader_recipe = _shipped_recipe("proofreader", args.proofreader_budget)

    progress = lambda s: print(s, flush=True)
    print(f"=== smoke test ===")
    print(f"base_url={args.base_url}  model={args.model}  profile={args.profile}")
    print(f"reviewer_budget={args.reviewer_budget}  proofreader_budget={args.proofreader_budget}")
    print(f"target repo: {_FIXTURE}")
    print()

    t0 = time.perf_counter()
    findings = await run_review(
        repo_root=_FIXTURE,
        provider=counted,
        reviewer_model=args.model,
        reviewer_profile=profile,
        proofreader_model=args.model,
        proofreader_profile=profile,
        reviewer_recipe=reviewer_recipe,
        proofreader_recipe=proofreader_recipe,
        progress=progress,
    )
    elapsed_s = time.perf_counter() - t0

    print()
    _report(counted, findings, elapsed_s)
    args.transcript.write_text(
        json.dumps(
            {
                "config": vars(args) | {"transcript": str(args.transcript)},
                "stats": {
                    "elapsed_s": elapsed_s,
                    "provider_calls": counted.call_total,
                    "assistant_with_tool_calls": counted.assistant_with_tool_calls,
                    "tool_calls_total": counted.tool_calls_total,
                    "tool_calls_unknown_name": counted.tool_calls_with_unknown_name,
                    "tool_calls_known": dict(counted.tool_calls_known),
                    "turn_latencies_ms": counted.turn_latencies_ms,
                },
                "findings": [f.model_dump(mode="json") for f in findings],
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    print(f"\ntranscript: {args.transcript}")
    return 0


def _shipped_recipe(name: str, turn_budget: int) -> Recipe:
    from secreview.pipeline import _default_recipe  # noqa: PLC0415

    base = _default_recipe(name)
    return Recipe(
        name=base.name,
        system_prompt=base.system_prompt,
        user_prompt_template=base.user_prompt_template,
        turn_budget=turn_budget,
    )


def _report(c: _CountingProvider, findings: list[Finding], elapsed_s: float) -> None:
    kept = kept_findings(findings)
    print("─" * 72)
    print(f"elapsed: {elapsed_s:.1f}s  ({c.call_total} provider calls)")
    if c.turn_latencies_ms:
        med = sorted(c.turn_latencies_ms)[len(c.turn_latencies_ms) // 2]
        print(
            f"  median turn latency: {med:.0f}ms"
            f"  (min {min(c.turn_latencies_ms):.0f}ms,"
            f" max {max(c.turn_latencies_ms):.0f}ms)"
        )
    print()
    print("── tool-call shape ──")
    print(f"  assistant turns with tool calls: {c.assistant_with_tool_calls}")
    print(f"  tool calls total:                {c.tool_calls_total}")
    print(f"  tool calls with unknown name:    {c.tool_calls_with_unknown_name}")
    if c.tool_calls_total:
        well_formed_rate = 1 - (c.tool_calls_with_unknown_name / c.tool_calls_total)
        print(f"  well-formed-name rate:           {well_formed_rate:.1%}")
    print(f"  tool-call breakdown:             {dict(c.tool_calls_known)}")
    print()
    print("── findings (raw / kept after proofreader) ──")
    print(f"  raw:    {len(findings)}")
    print(f"  kept:   {len(kept)}")
    for f in findings:
        verdict = f.proofread_verdict or "(no verdict)"
        print(
            f"    [{f.severity.value:>8}] {f.kind:<22} "
            f"{f.path}:{f.line_start}-{f.line_end}  →  {verdict}"
        )
    print()
    print("── precision / recall vs GROUND_TRUTH ──")
    matched_gt: set[int] = set()
    tps = 0
    for f in kept:
        for i, gt in enumerate(GROUND_TRUTH):
            if i in matched_gt:
                continue
            if _matches_ground_truth(f, gt):
                matched_gt.add(i)
                tps += 1
                break
    fps = len(kept) - tps
    fns = len(GROUND_TRUTH) - len(matched_gt)
    precision = tps / len(kept) if kept else 0.0
    recall = tps / len(GROUND_TRUTH)
    print(f"  true positives:  {tps}/{len(GROUND_TRUTH)}")
    print(f"  false positives: {fps}")
    print(f"  false negatives: {fns}")
    print(f"  precision:       {precision:.1%}")
    print(f"  recall:          {recall:.1%}")
    print()
    print("── milestone 0 gates ──")
    gate_calls = c.tool_calls_total > 0 and (
        c.tool_calls_with_unknown_name / max(c.tool_calls_total, 1) <= 0.05
    )
    gate_findings = len(kept) > 0
    gate_recall = recall >= 0.6
    print(f"  {'✅' if gate_calls else '❌'} ≥95% well-formed tool calls")
    print(f"  {'✅' if gate_findings else '❌'} ≥1 finding produced & kept")
    print(f"  {'✅' if gate_recall else '❌'} recall ≥ 60%")


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
