"""Reviewer → Proofreader orchestrator.

Stage 1 runs the reviewer loop with all read-only inspection tools plus
record_finding. The reviewer emits zero or more Findings into a sink.

Stage 2 runs the proofreader loop once per finding. The proofreader uses the
inspection tools and a `submit_verdict` tool; its verdict is written back
onto the Finding. Hash-staleness is checked outside the loop — if the on-disk
evidence no longer hashes to what the reviewer recorded, we auto-reject
without invoking the proofreader (the file has been edited).
"""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .loop import run_loop
from .models import Finding, Message, ProfileConfig, VerdictWrite
from .provider.base import Provider
from .scope import Scope
from .tools import (
    FindCallers,
    FindFiles,
    Grep,
    ListDir,
    ReadFile,
    ReadFunction,
    RecordFinding,
    SubmitVerdict,
    Tool,
)

Progress = Callable[[str], None]


@dataclass(frozen=True)
class Recipe:
    name: str
    system_prompt: str
    user_prompt_template: str
    turn_budget: int = 30


def load_recipe(path: Path | str) -> Recipe:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return Recipe(
        name=data["name"],
        system_prompt=data["system_prompt"],
        user_prompt_template=data["user_prompt_template"],
        turn_budget=int(data.get("turn_budget", 30)),
    )


def _default_recipe(name: str) -> Recipe:
    path = Path(__file__).parent / "recipes" / f"{name}.yaml"
    return load_recipe(path)


def _build_reviewer_tools(
    repo_root: Path, sink: list[Finding], scope: Scope
) -> list[Tool]:
    return [
        ReadFile(repo_root, scope),
        ReadFunction(repo_root, scope),
        Grep(repo_root, scope),
        FindCallers(repo_root, scope),
        FindFiles(repo_root, scope),
        ListDir(repo_root, scope),
        RecordFinding(repo_root, sink, scope),
    ]


def _build_proofreader_tools(
    repo_root: Path, verdict_holder: list[VerdictWrite], scope: Scope
) -> list[Tool]:
    return [
        ReadFile(repo_root, scope),
        ReadFunction(repo_root, scope),
        Grep(repo_root, scope),
        FindCallers(repo_root, scope),
        FindFiles(repo_root, scope),
        ListDir(repo_root, scope),
        SubmitVerdict(verdict_holder),
    ]


def _hash_still_valid(repo_root: Path, finding: Finding) -> bool:
    """True iff (repo_root/finding.path)[line_start:line_end] still hashes to
    `evidence_sha256`. False on any IO error or out-of-range."""
    try:
        target = (repo_root / finding.path).resolve()
        if not target.is_relative_to(repo_root.resolve()):
            return False  # paranoid — should already be caught upstream
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        slice_ = "\n".join(lines[finding.line_start - 1 : finding.line_end])
        return hashlib.sha256(slice_.encode("utf-8")).hexdigest() == finding.evidence_sha256
    except OSError:
        return False


async def run_review(
    *,
    repo_root: Path,
    provider: Provider,
    reviewer_model: str,
    reviewer_profile: ProfileConfig,
    proofreader_model: str,
    proofreader_profile: ProfileConfig,
    reviewer_recipe: Recipe | None = None,
    proofreader_recipe: Recipe | None = None,
    scope: Scope | None = None,
    progress: Progress | None = None,
) -> list[Finding]:
    """End-to-end review. Returns the list of findings, each annotated with
    a proofread verdict.

    `scope` controls which files the agent can see/touch. Defaults to
    everything in the repo. The scope is enforced by every read tool — it's
    not just advisory.
    """
    reviewer_recipe = reviewer_recipe or _default_recipe("reviewer")
    proofreader_recipe = proofreader_recipe or _default_recipe("proofreader")
    scope = scope or Scope.all()

    def emit(s: str) -> None:
        if progress is not None:
            progress(s)

    # --- Stage 1: reviewer.
    sink: list[Finding] = []
    reviewer_tools = _build_reviewer_tools(repo_root, sink, scope)
    scope_summary = (
        f"include={list(scope.include_patterns)}, "
        f"exclude={list(scope.exclude_patterns)}"
    )
    initial = [
        Message(role="system", content=reviewer_recipe.system_prompt),
        Message(
            role="user",
            content=reviewer_recipe.user_prompt_template.format(
                repo_root=repo_root, scope_summary=scope_summary
            ),
        ),
    ]
    emit("=== reviewer stage ===")
    await run_loop(
        provider=provider,
        model=reviewer_model,
        profile=reviewer_profile,
        tools=reviewer_tools,
        initial_messages=initial,
        turn_budget=reviewer_recipe.turn_budget,
        progress=progress,
    )
    emit(f"reviewer produced {len(sink)} candidate finding(s)")

    # --- Stage 2: proofreader, once per finding.
    for i, finding in enumerate(sink, start=1):
        emit(f"=== proofreader stage [{i}/{len(sink)}] {finding.kind} at {finding.path} ===")

        if not _hash_still_valid(repo_root, finding):
            finding.proofread_verdict = "reject"
            finding.proofread_reason = (
                "evidence hash mismatch — the cited lines have been edited since "
                "the reviewer recorded the finding. Re-run the review."
            )
            emit("  auto-rejected: hash mismatch")
            continue

        verdict_holder: list[VerdictWrite] = []
        proofreader_tools = _build_proofreader_tools(repo_root, verdict_holder, scope)
        initial = [
            Message(role="system", content=proofreader_recipe.system_prompt),
            Message(
                role="user",
                content=proofreader_recipe.user_prompt_template.format(
                    path=finding.path,
                    line_start=finding.line_start,
                    line_end=finding.line_end,
                    kind=finding.kind,
                    severity=finding.severity.value,
                    title=finding.title,
                    description=finding.description,
                    evidence=finding.evidence,
                ),
            ),
        ]
        await run_loop(
            provider=provider,
            model=proofreader_model,
            profile=proofreader_profile,
            tools=proofreader_tools,
            initial_messages=initial,
            turn_budget=proofreader_recipe.turn_budget,
            progress=progress,
        )

        if not verdict_holder:
            finding.proofread_verdict = "reject"
            finding.proofread_reason = (
                "proofreader did not submit a verdict within turn budget — rejected "
                "by default"
            )
            emit("  auto-rejected: no verdict submitted")
            continue

        # If the proofreader called submit_verdict more than once, the last
        # call wins. (We could also reject on multiple calls; this is more
        # forgiving and lets the model self-correct.)
        v = verdict_holder[-1]
        finding.proofread_verdict = v.verdict
        finding.proofread_reason = v.reason
        finding.proofread_downgraded_to = v.downgraded_to
        emit(f"  verdict: {v.verdict}")

    return sink


async def run_multipass_review(
    *,
    repo_root: Path,
    provider: Provider,
    reviewer_model: str,
    reviewer_profile: ProfileConfig,
    proofreader_model: str,
    proofreader_profile: ProfileConfig,
    section_recipe: Recipe | None = None,
    proofreader_recipe: Recipe | None = None,
    scope: Scope | None = None,
    max_files: int | None = None,
    section_timeout_s: float = 600.0,
    progress: Progress | None = None,
) -> list[Finding]:
    """Per-file reviewer pass: one section_recipe invocation per in-scope file.

    The model gets the file's content pre-loaded in its user prompt, removing
    the "which sections to focus on" decision from its plate — every file
    gets the same attention. Findings from all files merge into one sink,
    are deduplicated, and then proofread.

    `max_files` caps the count for sanity on very large repos. If None (the
    default), all in-scope files are reviewed. Files are sorted SMALLEST
    first — the heuristic "bigger = more vuln density" is backwards for
    training corpora where the canonical labs are stripped to minimum, and
    for production code where small files (handlers, models) tend to
    concentrate logic that's worth reviewing.

    `section_timeout_s` is the wall-clock cap for a single section's
    reviewer pass. If the model gets stuck in a runaway loop the
    in-loop `_detect_runaway` guard usually catches it within ~3 turns,
    but this timeout is the belt-and-braces backstop: if a single
    `complete()` call hangs or the model wedges in an unrecoverable
    state, this aborts the section and we move on.
    """
    section_recipe = section_recipe or _default_recipe("section_reviewer")
    proofreader_recipe = proofreader_recipe or _default_recipe("proofreader")
    scope = scope or Scope.all()

    def emit(s: str) -> None:
        if progress is not None:
            progress(s)

    # --- Discover in-scope files (smallest first — see docstring rationale).
    files = _enumerate_in_scope_files(repo_root, scope)
    if max_files is not None and len(files) > max_files:
        emit(
            f"capping review at {max_files} files (out of {len(files)} in-scope); "
            "skipping the largest"
        )
        files = files[:max_files]
    emit(f"multi-pass review: {len(files)} files in scope (section timeout {section_timeout_s:.0f}s)")

    # --- Stage 1: per-file reviewer.
    sink: list[Finding] = []
    for i, rel_path in enumerate(files, start=1):
        full_path = repo_root / rel_path
        try:
            content = _read_for_prompt(full_path)
        except OSError as exc:
            emit(f"[{i}/{len(files)}] {rel_path}: skipped — {exc}")
            continue
        line_count = content.count("\n") + 1

        emit(
            f"=== section [{i}/{len(files)}] {rel_path} ({line_count} lines) ==="
        )
        before = len(sink)
        reviewer_tools = _build_reviewer_tools(repo_root, sink, scope)
        initial = [
            Message(role="system", content=section_recipe.system_prompt),
            Message(
                role="user",
                content=section_recipe.user_prompt_template.format(
                    file_path=rel_path,
                    line_count=line_count,
                    file_content=content,
                ),
            ),
        ]
        try:
            await asyncio.wait_for(
                run_loop(
                    provider=provider,
                    model=reviewer_model,
                    profile=reviewer_profile,
                    tools=reviewer_tools,
                    initial_messages=initial,
                    turn_budget=section_recipe.turn_budget,
                    progress=progress,
                ),
                timeout=section_timeout_s,
            )
        except asyncio.TimeoutError:
            emit(f"  TIMED OUT reviewing {rel_path} after {section_timeout_s:.0f}s — skipping")
            continue
        except Exception as exc:  # noqa: BLE001 — never let one file kill the whole run
            emit(f"  ERROR reviewing {rel_path}: {exc}")
            continue
        emit(
            f"  added {len(sink) - before} finding(s); "
            f"total candidates so far: {len(sink)}"
        )

    # --- Dedupe candidates with identical (path, line_start, line_end).
    sink = _dedupe_findings(sink)
    emit(f"after dedup: {len(sink)} candidate finding(s)")

    # --- Stage 2: proofreader (same logic as run_review).
    for i, finding in enumerate(sink, start=1):
        emit(
            f"=== proofreader [{i}/{len(sink)}] {finding.kind} at {finding.path} ==="
        )

        if not _hash_still_valid(repo_root, finding):
            finding.proofread_verdict = "reject"
            finding.proofread_reason = (
                "evidence hash mismatch — the cited lines have been edited since "
                "the reviewer recorded the finding."
            )
            emit("  auto-rejected: hash mismatch")
            continue

        verdict_holder: list[VerdictWrite] = []
        proofreader_tools = _build_proofreader_tools(repo_root, verdict_holder, scope)
        initial = [
            Message(role="system", content=proofreader_recipe.system_prompt),
            Message(
                role="user",
                content=proofreader_recipe.user_prompt_template.format(
                    path=finding.path,
                    line_start=finding.line_start,
                    line_end=finding.line_end,
                    kind=finding.kind,
                    severity=finding.severity.value,
                    title=finding.title,
                    description=finding.description,
                    evidence=finding.evidence,
                ),
            ),
        ]
        try:
            await run_loop(
                provider=provider,
                model=proofreader_model,
                profile=proofreader_profile,
                tools=proofreader_tools,
                initial_messages=initial,
                turn_budget=proofreader_recipe.turn_budget,
                progress=progress,
            )
        except Exception as exc:  # noqa: BLE001
            finding.proofread_verdict = "reject"
            finding.proofread_reason = f"proofreader errored: {exc}"
            emit(f"  proofreader errored: {exc}")
            continue

        if not verdict_holder:
            finding.proofread_verdict = "reject"
            finding.proofread_reason = (
                "proofreader did not submit a verdict within turn budget"
            )
            emit("  auto-rejected: no verdict submitted")
            continue
        v = verdict_holder[-1]
        finding.proofread_verdict = v.verdict
        finding.proofread_reason = v.reason
        finding.proofread_downgraded_to = v.downgraded_to
        emit(f"  verdict: {v.verdict}")

    return sink


def _enumerate_in_scope_files(repo_root: Path, scope: Scope) -> list[str]:
    """Walk the repo and return repo-relative paths for every in-scope FILE,
    sorted SMALLEST first.

    Why smallest first: in vulnerable training corpora (PyGoat, DVWA,
    NodeGoat, Juice Shop) the canonical lab files are stripped to minimum —
    they often contain ONE clearly-visible vulnerability. Sorting biggest-
    first put those at the bottom of the priority list and they got cut by
    `max_files`. In production codebases small files (handlers, models,
    middleware) also tend to concentrate security-relevant logic. Either
    way, smallest-first is the right default.
    """
    import os

    _SKIP_DIRS = {
        ".git", ".hg", ".svn",
        "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache",
        "node_modules", ".venv", "venv", "dist", "build",
    }
    out: list[tuple[int, str]] = []  # (size, rel_path)
    root_resolved = repo_root.resolve()
    for dirpath, dirnames, filenames in os.walk(root_resolved):
        # Prune skip dirs in-place to avoid descending into them.
        dirnames[:] = [
            d for d in dirnames
            if d not in _SKIP_DIRS and not d.startswith(".")
        ]
        for fname in filenames:
            if fname.startswith("."):
                continue
            abs_path = Path(dirpath) / fname
            try:
                rel = abs_path.relative_to(root_resolved).as_posix()
            except ValueError:
                continue
            if not scope.is_in_scope(rel):
                continue
            try:
                size = abs_path.stat().st_size
            except OSError:
                continue
            out.append((size, rel))
    out.sort(key=lambda x: (x[0], x[1]))  # smallest first, name as tiebreak
    return [rel for _, rel in out]


def _read_for_prompt(path: Path) -> str:
    """Read a file's content for inlining into a section_reviewer prompt.

    Falls back to head+tail for files past read_file's full-content budget
    so we don't blow context on a 50K-line lockfile that slipped through scope.
    """
    # Re-use the read_file budget constants by importing lazily; keeps the
    # numbers in one place.
    from .tools.read_file import _MAX_BYTES, _MAX_LINES, _HEAD_LINES, _TAIL_LINES

    size = path.stat().st_size
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    if len(lines) <= _MAX_LINES and size <= _MAX_BYTES:
        return text
    # Head + tail with a clear marker.
    head = lines[: _HEAD_LINES]
    tail = lines[-_TAIL_LINES :] if len(lines) > _HEAD_LINES + _TAIL_LINES else []
    skipped = len(lines) - len(head) - len(tail)
    if skipped <= 0:
        return text
    return (
        "\n".join(head)
        + f"\n... [{skipped} lines omitted — use read_file with line_start/line_end] ...\n"
        + "\n".join(tail)
    )


def _dedupe_findings(findings: list[Finding]) -> list[Finding]:
    """Same (path, line_start, line_end) = same finding. Keep first."""
    seen: set[tuple[str, int, int]] = set()
    out: list[Finding] = []
    for f in findings:
        key = (f.path, f.line_start, f.line_end)
        if key in seen:
            continue
        seen.add(key)
        out.append(f)
    return out


def kept_findings(findings: list[Finding]) -> list[Finding]:
    """Filter out rejected findings. Used for SARIF emission and the human summary."""
    out: list[Finding] = []
    for f in findings:
        if f.proofread_verdict == "reject":
            continue
        if f.proofread_verdict == "downgrade" and f.proofread_downgraded_to is not None:
            f = f.model_copy(update={"severity": f.proofread_downgraded_to})
        out.append(f)
    return out


# Re-export `Any` so callers don't need to import everything to construct a recipe.
__all__ = [
    "Recipe",
    "load_recipe",
    "run_review",
    "run_multipass_review",
    "kept_findings",
]
_ = Any  # keep `Any` referenced; quiets unused-import linters
