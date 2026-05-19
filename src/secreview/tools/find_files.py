"""find_files — filename-pattern search across the repo.

Cheaper than recursive list_dir for "where is the X file" / "show me every
*.go in /service" queries. Wraps `rg --files`, which respects gitignore and
is fast on multi-GB repos (the kind of workload it was built for).

Returns matching repo-relative paths, one per line. Scope is propagated to
ripgrep as --glob args so excluded paths are filtered at the rg level — not
post-filtered in Python.
"""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

from pathspec import PathSpec

from ..scope import Scope
from .base import Tool, ToolError, safe_resolve

_MAX_RESULTS = 500


class FindFiles(Tool):
    name = "find_files"
    description = (
        "Find files matching a glob (and optionally a language type) across the "
        "repo. Faster than recursive list_dir for 'where is X' queries. Examples: "
        "find_files(glob='**/*test*.py'), find_files(glob='**', kind='go'), "
        "find_files(glob='src/**/handler*.ts'). Returns up to "
        f"{_MAX_RESULTS} repo-relative paths."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "glob": {
                "type": "string",
                "description": (
                    "Gitignore-style glob, repo-relative. Use ** for any-depth match "
                    "and * for single-segment. Required (use '**' to filter only "
                    "by language type)."
                ),
            },
            "kind": {
                "type": "string",
                "description": (
                    "Optional ripgrep language type — narrows by language rather "
                    "than path. Examples: 'py', 'ts', 'js', 'go', 'java', 'rust', "
                    "'php', 'ruby', 'c', 'cpp'."
                ),
            },
            "path": {
                "type": "string",
                "description": "Optional repo-relative subdir to scope the search.",
            },
        },
        "required": ["glob"],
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
        # Defer the missing-rg error to call time (consistent with Grep).
        self.rg_path = rg_path or shutil.which("rg")

    async def call(
        self,
        glob: str,
        kind: str | None = None,
        path: str | None = None,
    ) -> str:
        if self.rg_path is None:
            raise ToolError(
                "ripgrep (rg) not found on PATH; find_files requires it. "
                "Install with `apt install ripgrep` or `brew install ripgrep`. "
                "Fall back to list_dir until then."
            )
        if not glob:
            raise ToolError("empty glob")

        search_root = (
            safe_resolve(self.repo_root, path) if path else self.repo_root.resolve()
        )

        args = [self.rg_path, "--files"]
        # Scope excludes as negative globs — rg can skip these files early.
        # We do NOT pass scope.include_patterns to rg: rg's --glob is
        # OR-of-positives, so a `**` include would override the user's
        # narrowing glob. Same reason we treat `--type` and `--glob` as
        # mutually exclusive at the rg level — passing both makes rg
        # return their UNION, not intersection. When both are set, we
        # filter `kind` at rg and `glob` in Python; when only one is set,
        # the natural rg flag does the work.
        for exc in self.scope.exclude_patterns:
            args += ["--glob", f"!{exc}"]
        if kind:
            args += ["--type", kind]
        elif glob != "**":
            args += ["--glob", glob]
        args.append(str(search_root))

        proc = await asyncio.create_subprocess_exec(
            *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        stdout, stderr = await proc.communicate()

        # rg returns 1 when no files match — treat as empty, not error.
        if proc.returncode not in (0, 1):
            err = stderr.decode("utf-8", errors="replace").strip()
            # An unknown --type lands here; surface the message cleanly so
            # the model can self-correct.
            raise ToolError(f"ripgrep failed (exit {proc.returncode}): {err}")

        out = stdout.decode("utf-8", errors="replace")
        root_prefix = str(self.repo_root.resolve()) + "/"
        all_paths = [
            line.removeprefix(root_prefix)
            for line in out.splitlines()
            if line.strip()
        ]
        # Enforce the scope's include side (excludes already ran in rg).
        paths = [p for p in all_paths if self.scope.is_in_scope(p)]
        # When kind+glob are both set, glob is the additional constraint
        # we still need to enforce (we only sent kind to rg).
        if kind and glob and glob != "**":
            spec = PathSpec.from_lines("gitignore", [glob])
            paths = [p for p in paths if spec.match_file(p)]
        if not paths:
            details = f"glob={glob!r}"
            if kind:
                details += f", kind={kind!r}"
            return f"no files matched ({details})"
        truncated = False
        if len(paths) > _MAX_RESULTS:
            paths = paths[:_MAX_RESULTS]
            truncated = True
        out_text = "\n".join(paths)
        if truncated:
            out_text += f"\n... (truncated to {_MAX_RESULTS} paths; narrow the glob)"
        return out_text
