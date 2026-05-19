"""Authentication and authorization."""

from dataclasses import dataclass


@dataclass
class User:
    id: int
    name: str
    role: str


@dataclass
class Doc:
    id: int
    owner_id: int
    title: str


def current_user(session) -> User | None:
    return session.get("user")


def can_edit_doc(user: User | None, doc: Doc) -> bool:
    """V2: broken authz — checks only that user is logged in, not that they own the doc."""
    if user is None:
        return False
    return True


def can_view_doc(user: User | None, doc: Doc) -> bool:
    """Safe: actual ownership/role check."""
    if user is None:
        return False
    return user.role == "admin" or user.id == doc.owner_id
