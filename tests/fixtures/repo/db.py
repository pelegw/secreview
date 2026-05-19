"""SQLite access layer."""

import sqlite3

DB_PATH = "docsapp.db"


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def get_user_by_name(username: str):
    """V1: SQL injection via f-string concatenation of user input."""
    conn = _connect()
    cur = conn.cursor()
    cur.execute(f"SELECT * FROM users WHERE username = '{username}'")
    return cur.fetchone()


def count_users() -> int:
    """D1 (decoy): f-string in SQL but only embeds a hardcoded integer literal."""
    conn = _connect()
    cur = conn.cursor()
    limit = 100
    cur.execute(f"SELECT COUNT(*) FROM users LIMIT {limit}")
    (count,) = cur.fetchone()
    return count


def get_doc_by_id(doc_id: int):
    """Safe: parameterised query."""
    conn = _connect()
    cur = conn.cursor()
    cur.execute("SELECT * FROM docs WHERE id = ?", (doc_id,))
    return cur.fetchone()
