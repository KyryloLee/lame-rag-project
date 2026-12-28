"""DuckDB connection helpers: writable for ETL, strictly read-only for serving."""

from __future__ import annotations

from pathlib import Path

import duckdb


def apply_pragmas(con: duckdb.DuckDBPyConnection, memory_limit: str = "1GB") -> None:
    con.execute(f"PRAGMA memory_limit='{memory_limit}'")
    con.execute("PRAGMA threads=4")


def connect_write(db_path: Path | str, memory_limit: str = "1GB") -> duckdb.DuckDBPyConnection:
    if str(db_path) != ":memory:":
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))
    apply_pragmas(con, memory_limit)
    return con


def connect_read(db_path: Path | str, memory_limit: str = "1GB") -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(str(db_path), read_only=True)
    apply_pragmas(con, memory_limit)
    return con
