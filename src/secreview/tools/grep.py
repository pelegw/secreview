"""grep — wraps ripgrep. ripgrep MUST be on $PATH."""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

from ..scope import Scope
from .base import Tool, ToolError, safe_resolve

_MAX_RESULTS = 200
# Default --max-filesize. Skips minified bundles, lockfiles, SQL dumps,
# generated protos — anything the model almost certainly doesn't need to
# read line-by-line. Model can override per call.
_DEFAULT_MAX_FILESIZE = "1M"


class Grep(Tool):
    name = "grep"
    description = (
        "Search the repo for a pattern using ripgrep. Returns matches as "
        f"'path:line:matched_text' (max {_MAX_RESULTS} lines). Use glob to scope "
        "by suffix. By default skips files >1MB (minified bundles, lockfiles); "
        "raise max_filesize if you really need to scan a huge file."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "Regex. Use ripgrep-flavored syntax.",
            },
            "path": {
                "type": "string",
                "description": "Optional repo-relative subdir to search.",
            },
            "glob": {
                "type": "string",
                "description": "Optional ripgrep --glob (e.g. '*.py').",
            },
            "max_filesize": {
                "type": "string",
                "description": (
                    "Override the default 1M file-size cap. Accepts ripgrep "
                    "syntax: '500K', '2M', '0' to disable. Use only when "
                    "you specifically need to scan large files."
                ),
            },
        },
        "required": ["pattern"],
        "additionalProperties": False,
    }

    def __init__(
        self,
        repo_root: Path,
        scope: Scope | None = None,
        *,
        rg_path: str | None = None,
    ) -> None:
        self.repo_root = repo_root
        self.scope = scope or Scope.all()
        # Construct even when rg is missing — the harness should boot without
        # it, and only the model's attempt to call grep should fail. This
        # gracefully degrades to "the agent can use the other tools."
        self.rg_path = rg_path or shutil.which("rg")

    async def call(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        max_filesize: str | None = None,
    ) -> str:
        if self.rg_path is None:
            raise ToolError(
                "ripgrep (rg) not found on PATH; install with `apt install ripgrep` "
                "or `brew install ripgrep`. The grep and find_callers tools are "
                "unavailable until then; use read_file / list_dir instead."
            )
        if not pattern:
            raise ToolError("empty pattern")

        search_root = safe_resolve(self.repo_root, path) if path else self.repo_root.resolve()

        effective_max_filesize = max_filesize if max_filesize is not None else _DEFAULT_MAX_FILESIZE
        args = [
            self.rg_path,
            "--line-number",
            "--no-heading",
            "--color=never",
            "--max-count",
            "10",  # per-file cap
            "--max-columns",
            "300",
            "--max-filesize",
            effective_max_filesize,
        ]
        # Propagate Scope excludes to ripgrep — rg can skip them at the file
        # system level. We do NOT pass scope.include_patterns, because rg's
        # --glob is OR-of-positives: a default `**` include would override
        # the user's narrowing glob. Scope's include side is enforced via
        # post-filter below.
        for exc in self.scope.exclude_patterns:
            args += ["--glob", f"!{exc}"]
        if glob:
            args += ["--glob", glob]
        args += ["--", pattern, str(search_root)]

        proc = await asyncio.create_subprocess_exec(
            *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        stdout, stderr = await proc.communicate()

        # ripgrep returns 1 for "no matches"; treat as empty, not error.
        if proc.returncode not in (0, 1):
            err = stderr.decode("utf-8", errors="replace").strip()
            raise ToolError(f"ripgrep failed (exit {proc.returncode}): {err}")

        out = stdout.decode("utf-8", errors="replace")
        # Strip repo-root prefix so the model sees repo-relative paths.
        root_prefix = str(self.repo_root.resolve()) + "/"
        raw_lines = [
            line.removeprefix(root_prefix)
            for line in out.splitlines()
            if line.strip()
        ]
        # Enforce scope's include side. rg already applied excludes.
        # Each output line is `path:line:text`; check just the path.
        lines = [
            line for line in raw_lines
            if self.scope.is_in_scope(line.split(":", 1)[0])
        ]
        if not lines:
            return f"no matches for pattern {pattern!r}"
        if len(lines) > _MAX_RESULTS:
            lines = lines[:_MAX_RESULTS]
            lines.append(f"... (truncated to {_MAX_RESULTS} matches)")
        return "\n".join(lines)
