"""read_function — return the source of a named function, by AST.

Currently Python-only via stdlib `ast`. For other languages, install the
`[treesitter]` extra and we'll dispatch by suffix (planned, not yet wired).
"""

from __future__ import annotations

import ast
from pathlib import Path

from ..scope import Scope
from .base import Tool, ToolError, ensure_in_scope, safe_resolve


class ReadFunction(Tool):
    name = "read_function"
    description = (
        "Return the source of a named top-level or method function in a file, with "
        "line numbers. Cheaper than read_file for targeted lookups. Python only for "
        "now; other languages raise an error."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Repo-relative file path."},
            "name": {
                "type": "string",
                "description": (
                    "Function name. For methods, accepts 'ClassName.method_name'."
                ),
            },
        },
        "required": ["path", "name"],
        "additionalProperties": False,
    }

    def __init__(self, repo_root: Path, scope: Scope | None = None) -> None:
        self.repo_root = repo_root
        self.scope = scope or Scope.all()

    async def call(self, path: str, name: str) -> str:
        target = safe_resolve(self.repo_root, path)
        if not target.exists():
            raise ToolError(f"no such file: {path}")
        ensure_in_scope(self.repo_root, target, self.scope, is_dir=False)
        if target.suffix != ".py":
            raise ToolError(
                f"read_function currently supports .py only; got {target.suffix!r}. "
                "Use read_file for now."
            )

        source = target.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(source, filename=str(target))
        except SyntaxError as exc:
            raise ToolError(f"could not parse {path}: {exc}") from exc

        node = _find_function(tree, name)
        if node is None:
            raise ToolError(f"function {name!r} not found in {path}")

        lines = source.splitlines()
        # Walrus-protect: ast gives 1-indexed line numbers. end_lineno is always
        # set on parsed (not synthesised) nodes in 3.8+.
        start = node.lineno
        end = node.end_lineno or start
        slice_lines = lines[start - 1 : end]
        rendered = "\n".join(
            f"{i:>5}\t{line}" for i, line in enumerate(slice_lines, start=start)
        )
        return rendered


def _find_function(tree: ast.AST, qualified_name: str) -> ast.AST | None:
    """Resolve 'foo' (top-level) or 'Cls.method' (method)."""
    if "." in qualified_name:
        cls_name, method_name = qualified_name.split(".", 1)
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == cls_name:
                for sub in node.body:
                    if (
                        isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and sub.name == method_name
                    ):
                        return sub
        return None
    for node in ast.iter_child_nodes(tree):
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == qualified_name
        ):
            return node
    return None
