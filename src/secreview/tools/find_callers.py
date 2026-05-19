"""find_callers — heuristic 'who calls this function' across the repo.

Cheap deliberately: it's a ripgrep for `name(` and `.name(`. False positives
(e.g. variables that happen to share the name) are OK — the model decides.
"""

from __future__ import annotations

import re
from pathlib import Path

from ..scope import Scope
from .base import Tool, ToolError, safe_resolve
from .grep import Grep

_NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class FindCallers(Tool):
    name = "find_callers"
    description = (
        "Find call sites of a symbol across the repo (heuristic: 'name(' and "
        "'.name('). Returns 'path:line:matched_text' lines."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "symbol": {
                "type": "string",
                "description": "Function or method name (no parens). Letters/digits/underscore only.",
            },
            "path": {
                "type": "string",
                "description": "Optional repo-relative subdir to scope the search.",
            },
        },
        "required": ["symbol"],
        "additionalProperties": False,
    }

    def __init__(self, repo_root: Path, scope: Scope | None = None) -> None:
        self.repo_root = repo_root
        self.scope = scope or Scope.all()
        # Scope flows through to ripgrep via Grep's --glob args.
        self._grep = Grep(repo_root, scope=self.scope)

    async def call(self, symbol: str, path: str | None = None) -> str:
        if not _NAME_PATTERN.match(symbol):
            raise ToolError(
                f"invalid symbol name {symbol!r}; use a bare identifier (no parens, dots)"
            )
        # Validate path inside repo if supplied (Grep does this too, but be explicit).
        if path is not None:
            safe_resolve(self.repo_root, path)

        # `\b` works around `read_user(` matching `read_user_id(`; rg uses Rust regex
        # which supports \b.
        pattern = rf"\b{re.escape(symbol)}\("
        return await self._grep.call(pattern=pattern, path=path)
