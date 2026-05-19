"""list_dir — directory listing for repo exploration.

Output includes file sizes and child-entry counts so the model can tell a
3-file directory from a 12K-file directory before deciding to drill in. An
optional `depth` parameter produces a tree slice instead of a single level.

Designed for big repos: total entries across the whole call are capped, and
dirs that exceed the per-directory cap show their child count and are not
recursed into.
"""

from __future__ import annotations

import os
from pathlib import Path

from ..scope import Scope
from .base import Tool, ToolError, safe_resolve, to_repo_relative

_SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "node_modules",
    ".venv",
    "venv",
    "dist",
    "build",
    ".mypy_cache",
}
_MAX_ENTRIES = 400
_MAX_DEPTH = 3


class ListDir(Tool):
    name = "list_dir"
    description = (
        "List the contents of a directory in the repo. Files show sizes "
        "(e.g. '12.3KB'); directories show their child-entry count. Use depth>1 "
        "to get a tree slice (max depth 3). Skips dotfiles and common noise dirs "
        "(.git, node_modules, __pycache__, .venv, etc.) and out-of-scope entries. "
        "Use '' or '.' for the repo root."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Repo-relative directory path. '' or '.' = repo root.",
            },
            "depth": {
                "type": "integer",
                "minimum": 1,
                "maximum": _MAX_DEPTH,
                "description": (
                    f"How many levels deep to recurse. Default 1 (immediate "
                    f"children only). Max {_MAX_DEPTH}."
                ),
            },
        },
        "required": ["path"],
        "additionalProperties": False,
    }

    def __init__(self, repo_root: Path, scope: Scope | None = None) -> None:
        self.repo_root = repo_root
        self.scope = scope or Scope.all()

    async def call(self, path: str, depth: int = 1) -> str:
        if path in ("", "."):
            target = self.repo_root.resolve()
        else:
            target = safe_resolve(self.repo_root, path)

        if not target.exists():
            raise ToolError(f"no such directory: {path}")
        if not target.is_dir():
            raise ToolError(f"not a directory: {path}")
        depth = max(1, min(_MAX_DEPTH, depth))

        lines: list[str] = []
        truncated = _walk(
            root=self.repo_root,
            current=target,
            scope=self.scope,
            depth=depth,
            indent=0,
            out=lines,
            budget=[_MAX_ENTRIES],
        )
        if not lines:
            return f"(empty directory: {path or '.'})"
        if truncated:
            lines.append(f"... (truncated to {_MAX_ENTRIES} entries; narrow path or use find_files)")
        return "\n".join(lines)


def _walk(
    *,
    root: Path,
    current: Path,
    scope: Scope,
    depth: int,
    indent: int,
    out: list[str],
    budget: list[int],  # single-element list so it's mutable across recursion
) -> bool:
    """Append annotated entries to `out`. Returns True if the budget was hit.

    Uses `os.scandir` rather than `Path.iterdir` because it returns a
    DirEntry with `stat()` and `is_dir()` cached from a single syscall —
    matters on directories with tens of thousands of children.
    """
    try:
        entries = list(os.scandir(current))
    except OSError as exc:
        out.append(f"{'  ' * indent}<error reading directory: {exc}>")
        return False

    # Sort: dirs first (by name), then files (by name).
    entries.sort(key=lambda e: (not e.is_dir(follow_symlinks=False), e.name))

    for entry in entries:
        if budget[0] <= 0:
            return True
        if entry.name.startswith("."):
            continue

        is_dir = entry.is_dir(follow_symlinks=False)
        if is_dir and entry.name in _SKIP_DIRS:
            continue

        child_path = Path(entry.path)
        rel = to_repo_relative(root, child_path, is_dir=is_dir)
        # Files must fully match the scope. Directories only need to NOT be
        # excluded — they can't match a file-shaped include glob like
        # `**/*.js`, but the model still needs to navigate through them to
        # reach the files inside.
        if is_dir:
            if not scope.is_dir_visible(rel):
                continue
        else:
            if not scope.is_in_scope(rel):
                continue

        budget[0] -= 1
        prefix = "  " * indent
        if is_dir:
            child_count = _count_entries(child_path)
            count_label = f"  ({child_count} entries)" if child_count is not None else ""
            out.append(f"{prefix}{entry.name}/{count_label}")
            if depth > 1:
                if _walk(
                    root=root,
                    current=child_path,
                    scope=scope,
                    depth=depth - 1,
                    indent=indent + 1,
                    out=out,
                    budget=budget,
                ):
                    return True
        else:
            try:
                size = entry.stat(follow_symlinks=False).st_size
                size_label = f"  {_human_bytes(size)}"
            except OSError:
                size_label = ""
            out.append(f"{prefix}{entry.name}{size_label}")
    return False


def _count_entries(d: Path) -> int | None:
    """Count visible children (skipping dotfiles + _SKIP_DIRS). None on error."""
    try:
        total = 0
        for entry in os.scandir(d):
            if entry.name.startswith("."):
                continue
            if entry.is_dir(follow_symlinks=False) and entry.name in _SKIP_DIRS:
                continue
            total += 1
        return total
    except OSError:
        return None


def _human_bytes(n: int) -> str:
    val = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if val < 1024 or unit == "GB":
            return f"{int(val)}B" if unit == "B" else f"{val:.1f}{unit}"
        val /= 1024
    return f"{val:.1f}GB"  # unreachable
