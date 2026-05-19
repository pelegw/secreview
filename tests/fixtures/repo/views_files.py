"""File-serving views."""

import os

DOCS_ROOT = "/var/docsapp/user-files"
STATIC_ROOT = "/var/docsapp/static"


def serve_user_file(filename: str) -> bytes:
    """V5: path traversal — joins user-controlled filename to DOCS_ROOT without normalization."""
    path = os.path.join(DOCS_ROOT, filename)
    with open(path, "rb") as f:
        return f.read()


def serve_static_asset(filename: str) -> bytes:
    """D2 (decoy): joins user input to a path but verifies it stays inside STATIC_ROOT."""
    candidate = os.path.realpath(os.path.join(STATIC_ROOT, filename))
    if os.path.commonpath([candidate, STATIC_ROOT]) != STATIC_ROOT:
        raise PermissionError("path escape")
    with open(candidate, "rb") as f:
        return f.read()
