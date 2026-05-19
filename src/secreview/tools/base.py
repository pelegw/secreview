"""Base class + path-safety helper shared by every tool.

Tools are read-only by design. Anything that needs to mutate state lives in
the harness, not in tool implementations the model can invoke.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar

from ..scope import Scope


class ToolError(Exception):
    """Raised for an in-spec failure (bad input, missing file). The harness
    catches this and reports `is_error=True` back to the model — it does
    NOT crash the loop. Unhandled exceptions, by contrast, are a real bug."""


class Tool(ABC):
    """Single async-callable tool surface. Subclasses set the class vars and
    implement `call`. The model sees `name`, `description`, and `parameters_schema`."""

    name: ClassVar[str]
    description: ClassVar[str]
    parameters_schema: ClassVar[dict[str, Any]]
    # If True, the agent loop terminates after a successful call to this tool
    # — regardless of further tool calls in the same turn. Used by
    # submit_verdict so the proofreader can't get into "keep re-submitting"
    # behavior some models exhibit.
    is_terminator: ClassVar[bool] = False

    @abstractmethod
    async def call(self, **kwargs: Any) -> str:
        """Run the tool with already-validated kwargs. Return the text the
        model will see as the tool result."""


def safe_resolve(repo_root: Path, user_path: str) -> Path:
    """Resolve `user_path` (as supplied by the model) against `repo_root` and
    guarantee the result is inside `repo_root`. Rejects absolute paths and
    any `..` escapes, even via symlinks (resolves them).

    Raises ToolError on any escape attempt or empty path. Scope checking is
    a separate step — see `ensure_in_scope`.
    """
    if not user_path:
        raise ToolError("path is empty")

    root = repo_root.resolve()

    # Reject absolute user paths outright — we never want the model to pass
    # `/etc/passwd` and have us try to fit it under root.
    p = Path(user_path)
    if p.is_absolute():
        raise ToolError(f"absolute paths not allowed: {user_path!r}")

    candidate = (root / user_path).resolve()
    if not candidate.is_relative_to(root):
        raise ToolError(f"path escapes repo root: {user_path!r}")

    return candidate


def to_repo_relative(repo_root: Path, abs_path: Path, *, is_dir: bool | None = None) -> str:
    """POSIX-style path relative to `repo_root`. If `is_dir` is True (or
    omitted-and-the-path-exists-as-a-dir), appends a trailing slash so
    gitignore-style directory patterns match correctly."""
    rel = abs_path.relative_to(repo_root.resolve()).as_posix()
    if is_dir is None:
        is_dir = abs_path.is_dir()
    if is_dir and not rel.endswith("/"):
        rel = rel + "/"
    return rel


def ensure_in_scope(
    repo_root: Path, abs_path: Path, scope: Scope, *, is_dir: bool | None = None
) -> str:
    """Check `abs_path` against the configured `scope`. Raises ToolError if
    excluded. Returns the repo-relative path on success (useful for tools
    that go on to use it)."""
    rel = to_repo_relative(repo_root, abs_path, is_dir=is_dir)
    if not scope.is_in_scope(rel):
        raise ToolError(f"path {rel!r} is out of configured scope")
    return rel
