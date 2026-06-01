"""Command-line entry point. `secreview --help` for usage.

Kept deliberately thin: it parses args, loads config, wires together the
provider/profiles/recipes, calls `run_review`, and prints / writes results.
All actual logic lives in `pipeline`, `loop`, `provider`, `tools`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from . import __version__
from .config import InferenceConfig, RunConfig, load_config
from .findings import emit_sarif
from .models import Finding, Severity
from .pipeline import kept_findings, run_review
from .provider import (
    AnthropicProvider,
    OpenAICompatProvider,
    Provider,
    load_profile,
)
from .scope import Scope


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="secreview",
        description="Local-LLM security review (reviewer + proofreader, strictly local).",
    )
    p.add_argument("--version", action="version", version=f"secreview {__version__}")
    p.add_argument(
        "--repo",
        required=True,
        type=Path,
        help="Repository to review (must be a directory).",
    )
    p.add_argument(
        "--config",
        required=True,
        type=Path,
        help="Path to secreview.toml.",
    )
    p.add_argument(
        "--sarif",
        type=Path,
        default=None,
        help="Override output.sarif path from the config.",
    )
    p.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-turn progress lines.",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    if not args.repo.is_dir():
        print(f"error: --repo {args.repo} is not a directory", file=sys.stderr)
        return 2

    try:
        cfg = load_config(args.config)
    except FileNotFoundError:
        print(f"error: config file not found: {args.config}", file=sys.stderr)
        return 2
    except Exception as exc:  # pydantic, tomllib both raise
        print(f"error: bad config: {exc}", file=sys.stderr)
        return 2

    progress = None if args.quiet else lambda s: print(s, file=sys.stderr)
    return asyncio.run(_run(cfg, args.repo.resolve(), args.sarif, progress))


async def _run(
    cfg: RunConfig,
    repo: Path,
    sarif_override: Path | None,
    progress,
) -> int:
    provider = _build_provider(cfg.inference)
    reviewer_profile = load_profile(cfg.reviewer.profile)
    proofreader_profile = load_profile(cfg.proofreader.profile)

    scope = Scope.from_patterns(
        include=cfg.scope.include, exclude=cfg.scope.exclude
    )

    findings = await run_review(
        repo_root=repo,
        provider=provider,
        reviewer_model=cfg.reviewer.model,
        reviewer_profile=reviewer_profile,
        proofreader_model=cfg.proofreader.model,
        proofreader_profile=proofreader_profile,
        scope=scope,
        progress=progress,
    )

    materialized = kept_findings(findings)
    min_sev = cfg.output.min_severity
    kept = [f for f in materialized if f.severity.at_least(min_sev)]
    # Informational findings the threshold is hiding (opt-in to view).
    hidden_informational = sum(
        1
        for f in materialized
        if f.severity == Severity.INFORMATIONAL and not f.severity.at_least(min_sev)
    )

    sarif_path = sarif_override or (
        Path(cfg.output.sarif) if cfg.output.sarif else None
    )
    if sarif_path:
        sarif_path.write_text(json.dumps(emit_sarif(kept), indent=2), encoding="utf-8")
        print(f"wrote SARIF: {sarif_path}")

    _print_summary(
        kept,
        dropped=len(findings) - len(kept),
        hidden_informational=hidden_informational,
    )
    # Non-zero exit when findings remain — useful in CI.
    return 1 if kept else 0


def _build_provider(cfg: InferenceConfig) -> Provider:
    """Dispatch on `cfg.provider` to the right backend. Both providers honor
    `strict_local` (runtime host allowlist). The Anthropic provider reads
    its API key from the env var named by `api_key_env` if `api_key` is left
    at its default."""
    if cfg.provider == "openai_compat":
        return OpenAICompatProvider(
            base_url=cfg.base_url,
            api_key=cfg.api_key,
            strict_local=cfg.strict_local,
        )
    if cfg.provider == "anthropic":
        # Treat the default sentinel "local" as "read from env" — only an
        # explicitly-overridden api_key gets passed through. Keeps secrets
        # out of TOML by default.
        explicit_key = None if cfg.api_key in ("local", "", None) else cfg.api_key
        return AnthropicProvider(
            base_url=cfg.base_url,
            api_key=explicit_key,
            api_key_env=cfg.api_key_env,
            strict_local=cfg.strict_local,
        )
    raise ValueError(f"unknown provider: {cfg.provider!r}")


def _print_summary(
    kept: list[Finding], dropped: int, hidden_informational: int = 0
) -> None:
    by_sev: dict[Severity, int] = {s: 0 for s in Severity}
    for f in kept:
        by_sev[f.severity] += 1
    print()
    print(f"=== summary: {len(kept)} finding(s) kept, {dropped} dropped ===")
    if hidden_informational:
        print(
            f"  ({hidden_informational} informational finding(s) hidden — "
            f"set min_severity=informational to show)"
        )
    for sev in [
        Severity.CRITICAL,
        Severity.HIGH,
        Severity.MEDIUM,
        Severity.LOW,
        Severity.INFORMATIONAL,
    ]:
        if by_sev[sev]:
            print(f"  {sev.value:>8}: {by_sev[sev]}")
    if not kept:
        return
    print()
    for f in kept:
        print(f"  [{f.severity.value}] {f.kind}: {f.path}:{f.line_start}-{f.line_end}")
        print(f"      {f.title}")


if __name__ == "__main__":
    raise SystemExit(main())
