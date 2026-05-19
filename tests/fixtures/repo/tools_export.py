"""CSV export tools."""

import os
import shlex
import subprocess


def export_table_csv(table_name: str, out_path: str) -> None:
    """V4: command injection — table_name interpolated into a shell string."""
    cmd = f"sqlite3 docsapp.db '.dump {table_name}' | grep INSERT > {out_path}"
    os.system(cmd)


def export_table_csv_safe(table_name: str, out_path: str) -> None:
    """Safe variant kept for reference."""
    if not table_name.isidentifier():
        raise ValueError("invalid table name")
    with open(out_path, "wb") as f:
        subprocess.run(
            ["sqlite3", "docsapp.db", f".dump {shlex.quote(table_name)}"],
            stdout=f,
            check=True,
        )
