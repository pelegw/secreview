"""Run secreview against every cloned eval target, save outputs.

Per target, writes under `eval_results/<target>/`:
- secreview.sarif      — SARIF 2.1.0
- transcript.json      — full RecordingProvider trace (all provider calls)
- summary.txt          — human-readable rundown (tool-call stats, findings)
- run.log              — stdout/stderr stream
- secreview.toml       — the config used (for reproducibility)

Run with:
    uv run python scripts/eval_all_targets.py [--targets pygoat,dvwa,...] \\
        [--base-url http://localhost:8080/v1] [--model qwen3.6-35b-a3b]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from secreview import __version__
from secreview.dev.recording import RecordingProvider
from secreview.findings.sarif import emit_sarif
from secreview.models import Finding, Message
from secreview.pipeline import Recipe, kept_findings, run_multipass_review
from secreview.provider import OpenAICompatProvider, load_profile
from secreview.scope import Scope

_REPO_ROOT = Path(__file__).resolve().parent.parent
_EVAL_ROOT = _REPO_ROOT / "eval_targets"
_OUTPUT_ROOT = _REPO_ROOT / "eval_results"

TARGETS: list[dict[str, Any]] = [
    {
        "name": "pygoat",
        "language": "Python/Django",
        "include": ["**/*.py", "**/*.html"],
        "exclude": [
            "**/migrations/**",
            "**/__pycache__/**",
            "**/venv/**",
            "**/.venv/**",
            "**/staticfiles/**",
            "**/static/**",
            "**/tests/**",
            "**/test_*.py",
        ],
        "section_budget": 12,
        "proofreader_budget": 10,
        "max_files": None,
    },
    {
        "name": "dvwa",
        "language": "PHP",
        "include": ["**/*.php"],
        "exclude": [
            "**/vendor/**",
            "**/external/**",
            "**/docs/**",
            "**/dvwa/includes/DBMS/**",
        ],
        "section_budget": 12,
        "proofreader_budget": 10,
        "max_files": None,
    },
    {
        "name": "nodegoat",
        "language": "Node.js",
        "include": ["**/*.js"],
        "exclude": [
            "**/node_modules/**",
            "**/dist/**",
            "**/build/**",
            "**/test/**",
            "**/tests/**",
            "**/coverage/**",
            "**/artifacts/**",
        ],
        "section_budget": 12,
        "proofreader_budget": 10,
        "max_files": None,
    },
    {
        "name": "juice-shop",
        "language": "TypeScript/Node",
        "include": ["**/*.ts", "**/*.js"],
        "exclude": [
            "**/node_modules/**",
            "**/dist/**",
            "**/frontend/dist/**",
            "**/build/**",
            "**/test/**",
            "**/tests/**",
            "**/coverage/**",
            "**/*.spec.ts",
            "**/*.test.ts",
            "**/data/static/**",
            "**/.angular/**",
            "**/screenshots/**",
            "**/i18n/**",
            "**/assets/**",
        ],
        # Biggest target (515 source files) — cap to keep runtime bounded.
        "section_budget": 12,
        "proofreader_budget": 10,
        "max_files": None,
    },
    {
        "name": "cpp",
        "language": "C++",
        "repo": "/home/peleg/security-scanners-benchmark-master/cpp",
        "include": ["**/*.cpp", "**/*.cc", "**/*.cxx", "**/*.hpp", "**/*.h"],
        "exclude": ["**/build/**", "**/cmake-build*/**", "**/tools/**"],
        "section_budget": 12,
        "proofreader_budget": 10,
        "max_files": None,
    },
    {
        "name": "java-spring",
        "language": "Java/Spring Boot",
        "repo": "/home/peleg/security-scanners-benchmark-master/java-spring",
        "include": ["**/*.java", "**/*.html", "**/application*.properties"],
        "exclude": [
            "**/test/**",
            "**/*Tests.java",
            "**/build/**",
            "**/.gradle/**",
            "**/gradle/wrapper/**",
            "**/images/**",
        ],
        "section_budget": 12,
        "proofreader_budget": 10,
        "max_files": None,
    },
]


def _recipe(name: str, turn_budget: int) -> Recipe:
    from secreview.pipeline import _default_recipe  # noqa: PLC0415

    base = _default_recipe(name)
    return Recipe(
        name=base.name,
        system_prompt=base.system_prompt,
        user_prompt_template=base.user_prompt_template,
        turn_budget=turn_budget,
    )


def _stamp() -> str:
    return datetime.now().strftime("%H:%M:%S")


class _Logger:
    """File + stdout sink for progress messages."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self._fh = log_path.open("w", encoding="utf-8", buffering=1)  # line-buffered

    def __call__(self, msg: str) -> None:
        line = f"[{_stamp()}] {msg}"
        print(line, flush=True)
        self._fh.write(line + "\n")

    def close(self) -> None:
        self._fh.close()


class _CountingRecorder:
    """Wraps RecordingProvider, adds per-call counters for the summary —
    tool-call shape, turn latency, and (new) token usage + server-side
    timings broken out per call."""

    def __init__(self, inner: RecordingProvider) -> None:
        self._inner = inner
        self.tool_calls_total = 0
        self.tool_calls_known: Counter[str] = Counter()
        self.tool_calls_unknown = 0
        self.turn_latencies_ms: list[float] = []
        # Token + timing aggregates. Keys are summed across calls; we
        # accept whatever keys the provider sets, so this scales with
        # whatever the server reports (Anthropic adds cache_*_input_tokens,
        # llama.cpp adds prompt_n/predicted_n, etc.).
        self.usage_totals: Counter[str] = Counter()
        self.timings_totals: Counter[str] = Counter()
        self.usage_calls_with_data = 0
        self.timings_calls_with_data = 0

    @property
    def records(self) -> list[dict[str, Any]]:
        return self._inner.records

    async def complete(self, **kwargs: Any) -> Message:
        # Snapshot the known tool names BEFORE awaiting. Under concurrency
        # (>1 in-flight `complete` calls) the recorder is shared, so we
        # mustn't park request-specific state on `self` across the await
        # boundary — the other in-flight call would clobber it.
        known_tool_names = {t.name for t in kwargs["tools"]}
        t0 = time.perf_counter()
        msg = await self._inner.complete(**kwargs)
        self.turn_latencies_ms.append((time.perf_counter() - t0) * 1000)
        for tc in msg.tool_calls:
            self.tool_calls_total += 1
            if tc.name in known_tool_names:
                self.tool_calls_known[tc.name] += 1
            else:
                self.tool_calls_unknown += 1
        if msg.usage:
            self.usage_calls_with_data += 1
            for k, v in msg.usage.items():
                if isinstance(v, (int, float)):
                    self.usage_totals[k] += v
        if msg.timings:
            self.timings_calls_with_data += 1
            for k, v in msg.timings.items():
                if isinstance(v, (int, float)):
                    self.timings_totals[k] += v
        return msg


def _format_summary(
    *,
    target: dict[str, Any],
    findings: list[Finding],
    kept: list[Finding],
    elapsed_s: float,
    counter: _CountingRecorder,
) -> str:
    out: list[str] = []
    out.append(f"=== {target['name']} ({target['language']}) ===")
    out.append(f"elapsed:           {elapsed_s:.1f}s ({len(counter.records)} provider calls)")
    if counter.turn_latencies_ms:
        sorted_lat = sorted(counter.turn_latencies_ms)
        med = sorted_lat[len(sorted_lat) // 2]
        out.append(
            f"turn latency:      median {med:.0f}ms  "
            f"(min {min(sorted_lat):.0f}ms, max {max(sorted_lat):.0f}ms)"
        )
    out.append("")
    out.append("── tool-call shape ──")
    out.append(f"  total:             {counter.tool_calls_total}")
    out.append(f"  unknown name:      {counter.tool_calls_unknown}")
    if counter.tool_calls_total:
        well_formed = 1 - (counter.tool_calls_unknown / counter.tool_calls_total)
        out.append(f"  well-formed rate:  {well_formed:.1%}")
    out.append(f"  breakdown:         {dict(counter.tool_calls_known)}")
    out.append("")
    if counter.usage_totals:
        out.append("── token usage ──")
        out.append(f"  calls reporting usage: {counter.usage_calls_with_data}/{len(counter.records)}")
        for k in sorted(counter.usage_totals):
            v = counter.usage_totals[k]
            out.append(f"  {k:32s} {v:>12,}")
        # Derived: input/output ratio if both present
        in_tok = (counter.usage_totals.get('input_tokens', 0)
                  + counter.usage_totals.get('prompt_tokens', 0))
        out_tok = (counter.usage_totals.get('output_tokens', 0)
                   + counter.usage_totals.get('completion_tokens', 0))
        if in_tok and out_tok:
            out.append(f"  input/output ratio:              {in_tok / out_tok:>11.1f}:1")
        # Cache-hit rate (Anthropic)
        cache_read = counter.usage_totals.get('cache_read_input_tokens', 0)
        cache_create = counter.usage_totals.get('cache_creation_input_tokens', 0)
        if cache_read or cache_create:
            cached = cache_read
            uncached = in_tok - cache_read  # fresh input
            if in_tok:
                out.append(f"  cache hit rate (of input):       {100 * cached / in_tok:>11.1f}%")
            out.append(f"  cache writes (fresh-cached):    {cache_create:>12,}")
        out.append("")
    if counter.timings_totals:
        out.append("── server-reported timings (llama.cpp) ──")
        prompt_ms = counter.timings_totals.get('prompt_ms', 0)
        predicted_ms = counter.timings_totals.get('predicted_ms', 0)
        total_server_ms = prompt_ms + predicted_ms
        out.append(f"  calls reporting timings: {counter.timings_calls_with_data}/{len(counter.records)}")
        if prompt_ms:
            out.append(f"  prompt processing total:    {prompt_ms / 1000:>11,.1f} s")
        if predicted_ms:
            out.append(f"  generation total:           {predicted_ms / 1000:>11,.1f} s")
        if total_server_ms:
            out.append(f"  prompt / (prompt+gen):       {100 * prompt_ms / total_server_ms:>11.1f}%")
        for k in ('prompt_n', 'predicted_n'):
            if k in counter.timings_totals:
                out.append(f"  {k:32s} {counter.timings_totals[k]:>12,.0f}")
        out.append("")
    out.append("── findings ──")
    out.append(f"  raw:               {len(findings)}")
    out.append(f"  kept:              {len(kept)}")
    if findings:
        out.append("")
        out.append("  raw findings (with verdicts):")
        for f in findings:
            v = f.proofread_verdict or "(no verdict)"
            out.append(
                f"    [{f.severity.value:>8}] {f.kind:<22} "
                f"{f.path}:{f.line_start}-{f.line_end}  →  {v}"
            )
    if kept:
        out.append("")
        out.append("  kept findings:")
        for f in kept:
            out.append(
                f"    [{f.severity.value:>8}] {f.kind:<22} "
                f"{f.path}:{f.line_start}-{f.line_end}"
            )
            out.append(f"        {f.title}")
    return "\n".join(out)


async def _run_one(
    target: dict[str, Any],
    *,
    base_url: str,
    model: str,
    profile_name: str,
    concurrency: int = 1,
) -> dict[str, Any]:
    name = target["name"]
    out_dir = _OUTPUT_ROOT / name
    out_dir.mkdir(parents=True, exist_ok=True)

    log = _Logger(out_dir / "run.log")
    try:
        # A target may point at an absolute repo path; default to eval_targets/<name>.
        repo_path = Path(target["repo"]).resolve() if target.get("repo") else _EVAL_ROOT / name
        if not repo_path.is_dir():
            log(f"SKIP {name}: not cloned at {repo_path}")
            return {"name": name, "status": "skipped"}

        log(f"=== {name} ({target['language']}) ===")
        log(f"repo:               {repo_path}")
        log(f"include patterns:   {target['include']}")
        log(f"exclude patterns:   {len(target['exclude'])} entries")
        log(f"mode:               MULTI-PASS (one reviewer per file)")
        log(f"section budget:     {target['section_budget']} turns/file")
        log(f"proofreader budget: {target['proofreader_budget']}")
        log(f"max files:          {target['max_files']}")
        log(f"concurrency:        {concurrency}")
        log(f"model:              {model}  (profile: {profile_name})")

        inner = OpenAICompatProvider(base_url=base_url, api_key="local")
        recorder = RecordingProvider(inner)
        counter = _CountingRecorder(recorder)
        profile = load_profile(profile_name)
        scope = Scope.from_patterns(
            include=target["include"], exclude=target["exclude"]
        )

        t0 = time.perf_counter()
        findings = await run_multipass_review(
            repo_root=repo_path,
            provider=counter,
            reviewer_model=model,
            reviewer_profile=profile,
            proofreader_model=model,
            proofreader_profile=profile,
            scope=scope,
            section_recipe=_recipe("section_reviewer", target["section_budget"]),
            proofreader_recipe=_recipe("proofreader", target["proofreader_budget"]),
            max_files=target["max_files"],
            progress=log,
            concurrency=concurrency,
        )
        elapsed = time.perf_counter() - t0

        kept = kept_findings(findings)
        summary_text = _format_summary(
            target=target,
            findings=findings,
            kept=kept,
            elapsed_s=elapsed,
            counter=counter,
        )

        # Persist all artifacts.
        (out_dir / "secreview.sarif").write_text(
            json.dumps(emit_sarif(kept), indent=2), encoding="utf-8"
        )
        (out_dir / "summary.txt").write_text(summary_text, encoding="utf-8")
        (out_dir / "transcript.json").write_text(
            json.dumps(
                {
                    "metadata": {
                        "target": name,
                        "language": target["language"],
                        "model": model,
                        "profile": profile_name,
                        "base_url": base_url,
                        "harness_version": __version__,
                        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "mode": "multipass",
                        "section_budget": target["section_budget"],
                        "proofreader_budget": target["proofreader_budget"],
                        "max_files": target["max_files"],
                        "scope_include": target["include"],
                        "scope_exclude": target["exclude"],
                        "elapsed_s": elapsed,
                        "provider_calls": len(recorder.records),
                        "tool_calls_total": counter.tool_calls_total,
                        "tool_calls_known": dict(counter.tool_calls_known),
                        "tool_calls_unknown": counter.tool_calls_unknown,
                        "turn_latencies_ms": counter.turn_latencies_ms,
                        "usage_totals": dict(counter.usage_totals),
                        "timings_totals": dict(counter.timings_totals),
                        "usage_calls_with_data": counter.usage_calls_with_data,
                        "timings_calls_with_data": counter.timings_calls_with_data,
                    },
                    "calls": recorder.records,
                    "findings_raw": [f.model_dump(mode="json") for f in findings],
                    "findings_kept": [f.model_dump(mode="json") for f in kept],
                },
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )

        log("")
        log(summary_text)
        return {
            "name": name,
            "status": "ok",
            "elapsed_s": elapsed,
            "raw": len(findings),
            "kept": len(kept),
        }
    except Exception as exc:
        log(f"ERROR {name}: {exc}")
        log(traceback.format_exc())
        return {"name": name, "status": "error", "error": str(exc)}
    finally:
        log.close()


def _format_index(results: list[dict[str, Any]]) -> str:
    out = ["# secreview eval results", ""]
    out.append(f"_Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')}_")
    out.append("")
    out.append("| Target | Status | Elapsed | Raw findings | Kept |")
    out.append("|---|---|---|---|---|")
    for r in results:
        if r["status"] == "ok":
            out.append(
                f"| [{r['name']}](./{r['name']}/summary.txt) "
                f"| ✅ ok "
                f"| {r['elapsed_s']:.0f}s "
                f"| {r['raw']} "
                f"| {r['kept']} |"
            )
        elif r["status"] == "skipped":
            out.append(f"| {r['name']} | ⏭ skipped | — | — | — |")
        else:
            out.append(f"| {r['name']} | ❌ error | — | — | — |")
    out.append("")
    out.append("Each subdirectory contains:")
    out.append("- `summary.txt` — human-readable rundown")
    out.append("- `secreview.sarif` — SARIF 2.1.0 output")
    out.append("- `transcript.json` — full provider trace + per-call latencies")
    out.append("- `run.log` — streamed progress log")
    return "\n".join(out)


async def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://localhost:8080/v1")
    p.add_argument("--model", default="qwen3.6-35b-a3b")
    p.add_argument("--profile", default="qwen3.6")
    p.add_argument(
        "--targets",
        default=",".join(t["name"] for t in TARGETS),
        help=(
            "Comma-separated subset of targets to run. Available: "
            + ",".join(t["name"] for t in TARGETS)
        ),
    )
    p.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help=(
            "How many sections (and verdicts) to keep in flight against the "
            "provider at once. 1 (default) preserves the original serial "
            "behaviour and is the right choice for llama.cpp. Bump to 4-16 "
            "against vLLM/TGI to use continuous batching. Each concurrent "
            "slot holds one outstanding HTTP request to the inference server."
        ),
    )
    args = p.parse_args(argv)
    if args.concurrency < 1:
        p.error("--concurrency must be at least 1")
    selected = set(args.targets.split(","))

    _OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    print(f"output dir:  {_OUTPUT_ROOT}", flush=True)
    print(f"base_url:    {args.base_url}", flush=True)
    print(f"model:       {args.model}  (profile: {args.profile})", flush=True)
    print(f"targets:     {sorted(selected)}", flush=True)
    print(f"concurrency: {args.concurrency}", flush=True)
    print("", flush=True)

    results: list[dict[str, Any]] = []
    for target in TARGETS:
        if target["name"] not in selected:
            continue
        result = await _run_one(
            target,
            base_url=args.base_url,
            model=args.model,
            profile_name=args.profile,
            concurrency=args.concurrency,
        )
        results.append(result)
        # Write the index incrementally so partial runs are still useful.
        (_OUTPUT_ROOT / "INDEX.md").write_text(_format_index(results), encoding="utf-8")
        print(f"\n--- finished {target['name']}: {result['status']} ---\n", flush=True)

    print("\n=== ALL DONE ===", flush=True)
    print(f"index: {_OUTPUT_ROOT / 'INDEX.md'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
