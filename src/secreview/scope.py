"""Scope: which paths in the repo are in/out of bounds for the model.

Backed by `pathspec` so the syntax is gitignore-flavored — patterns the team
already knows. Exclude precedence wins: a file matching any exclude pattern
is out of scope regardless of include matches.

Used by every read-tool: `read_file`, `read_function`, `grep`, `find_callers`,
`list_dir`, `record_finding`. The defaults (everything in, nothing out) let
tools be constructed without a scope where the test doesn't care.
"""

from __future__ import annotations

from dataclasses import dataclass

from pathspec import PathSpec


@dataclass(frozen=True)
class Scope:
    """Holds compiled include/exclude PathSpecs and answers in-scope queries."""

    include_patterns: tuple[str, ...]
    exclude_patterns: tuple[str, ...]
    _include_spec: PathSpec
    _exclude_spec: PathSpec

    @classmethod
    def from_patterns(
        cls,
        include: list[str] | tuple[str, ...] | None = None,
        exclude: list[str] | tuple[str, ...] | None = None,
    ) -> "Scope":
        inc = tuple(include) if include else ("**",)
        exc = tuple(exclude) if exclude else ()
        return cls(
            include_patterns=inc,
            exclude_patterns=exc,
            _include_spec=PathSpec.from_lines("gitignore", inc),
            _exclude_spec=PathSpec.from_lines("gitignore", exc),
        )

    @classmethod
    def all(cls) -> "Scope":
        """Default scope: everything in, nothing out. Used by tools/tests that
        don't care about scoping."""
        return cls.from_patterns()

    def is_in_scope(self, repo_relative_path: str) -> bool:
        """True iff `repo_relative_path` (a FILE) should be visible to the model.

        `repo_relative_path` must be POSIX-style (forward slashes), relative
        to the repo root, with no leading './' or '/'.
        """
        p = repo_relative_path.lstrip("./").lstrip("/")
        if self._exclude_spec.match_file(p):
            return False
        return self._include_spec.match_file(p)

    def is_dir_visible(self, repo_relative_path: str) -> bool:
        """True iff the model should be allowed to NAVIGATE into a directory.

        Differs from `is_in_scope`: a directory like `app/` cannot match an
        include glob like `**/*.js`, but the agent still needs to see it to
        find the .js files inside. So directories are visible unless an
        EXCLUDE pattern matches them — include patterns don't apply.

        Pass paths without trailing slash — we add one before matching so
        gitignore-style directory-only patterns (`node_modules/`) apply.
        """
        p = repo_relative_path.lstrip("./").lstrip("/")
        if not p.endswith("/"):
            p = p + "/"
        return not self._exclude_spec.match_file(p)

    def __repr__(self) -> str:
        return (
            f"Scope(include={list(self.include_patterns)},"
            f" exclude={list(self.exclude_patterns)})"
        )
