"""Unit tests for the Scope class. Pre-tool integration; just gitignore-style
matching behavior."""

from __future__ import annotations

from secreview.scope import Scope


def test_default_scope_includes_everything() -> None:
    s = Scope.all()
    assert s.is_in_scope("a.py")
    assert s.is_in_scope("src/secreview/cli.py")
    assert s.is_in_scope("deeply/nested/thing.txt")


def test_include_only_specific_globs() -> None:
    s = Scope.from_patterns(include=["**/*.py"])
    assert s.is_in_scope("a.py")
    assert s.is_in_scope("src/x.py")
    assert not s.is_in_scope("a.md")
    assert not s.is_in_scope("src/x.json")


def test_exclude_takes_precedence() -> None:
    s = Scope.from_patterns(include=["**/*"], exclude=["node_modules/**"])
    assert s.is_in_scope("src/app.py")
    assert not s.is_in_scope("node_modules/foo.js")
    assert not s.is_in_scope("node_modules/sub/bar.js")


def test_directory_pattern_excludes_subtree() -> None:
    s = Scope.from_patterns(include=["**/*"], exclude=["vendor/"])
    assert not s.is_in_scope("vendor/lib.go")
    assert not s.is_in_scope("vendor/sub/lib.go")


def test_include_and_exclude_compose() -> None:
    s = Scope.from_patterns(
        include=["**/*.py", "**/*.js"],
        exclude=["**/test_*.py", "**/node_modules/**"],
    )
    assert s.is_in_scope("src/app.py")
    assert s.is_in_scope("frontend/index.js")
    assert not s.is_in_scope("tests/test_app.py")
    assert not s.is_in_scope("src/node_modules/x.js")
    assert not s.is_in_scope("README.md")


def test_strips_leading_slash_and_dotslash() -> None:
    s = Scope.from_patterns(include=["src/**"])
    # All three forms should match the same.
    assert s.is_in_scope("src/app.py")
    assert s.is_in_scope("./src/app.py")
    assert s.is_in_scope("/src/app.py")


def test_repr_shows_patterns() -> None:
    s = Scope.from_patterns(include=["a/*"], exclude=["b/*"])
    text = repr(s)
    assert "a/*" in text
    assert "b/*" in text


# ----------------------------- is_dir_visible ----------------------------- #


def test_dir_visible_when_include_is_file_shaped() -> None:
    """A file-shaped include like `**/*.js` should NOT block navigation
    into directories — only files are filtered by includes."""
    s = Scope.from_patterns(include=["**/*.js"])
    # The dir itself does not match the include glob...
    assert not s.is_in_scope("app")
    # ...but the model must be able to list it to find the .js inside.
    assert s.is_dir_visible("app")


def test_dir_visible_respects_excludes() -> None:
    s = Scope.from_patterns(exclude=["node_modules/"])
    assert not s.is_dir_visible("node_modules")
    assert not s.is_dir_visible("node_modules/sub")
    assert s.is_dir_visible("src")


def test_dir_visible_default_scope_allows_all() -> None:
    s = Scope.all()
    assert s.is_dir_visible("anywhere")
    assert s.is_dir_visible("anywhere/deep")
