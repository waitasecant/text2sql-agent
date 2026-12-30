"""Sandboxed, read-only SQL execution for SQLite (BIRD) and DuckDB (TPC-DS, later the lakehouse).

Layers of protection, outermost first:
1. ``validate_sql``: exactly one statement, and it must be a query (SELECT / WITH / set op).
2. Read-only connections (SQLite ``mode=ro`` + ``query_only``; DuckDB ``read_only``).
3. DuckDB: no file or network access from SQL (``enable_external_access=false``), settings locked.
4. A wall-clock timeout and a row cap on every query.

Generated SQL is untrusted input. The prompt is never a security boundary.
"""

from __future__ import annotations

import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import duckdb
import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError, TokenError

ErrorKind = Literal["rejected", "timeout", "db_error"]
Validation = Literal["parsed", "fallback"]

_LEADING_KEYWORD = re.compile(r"^\s*(?:--[^\n]*\n\s*|/\*.*?\*/\s*)*(select|with)\b", re.I | re.S)


@dataclass
class ExecResult:
    columns: list[str] = field(default_factory=list)
    rows: list[tuple[Any, ...]] = field(default_factory=list)
    error: str | None = None
    error_kind: ErrorKind | None = None
    truncated: bool = False
    elapsed_ms: float = 0.0
    validation: Validation | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


class SqlRejected(Exception):
    pass


def validate_sql(sql: str, dialect: str) -> Validation:
    """Raise SqlRejected unless ``sql`` is a single read-only query.

    If sqlglot cannot parse the SQL (it does not cover every dialect feature), fall back to a
    leading-keyword check and rely on the read-only connection, instead of rejecting SQL that
    the database itself would accept.
    """
    try:
        statements = [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
    except (ParseError, TokenError):
        if _LEADING_KEYWORD.match(sql) and ";" not in sql.strip().rstrip(";"):
            return "fallback"
        raise SqlRejected("could not parse SQL") from None
    if len(statements) != 1:
        raise SqlRejected(f"expected 1 statement, got {len(statements)}")
    stmt = statements[0]
    if not isinstance(stmt, exp.Query):
        raise SqlRejected(f"only queries are allowed, got {stmt.key.upper()}")
    for node in stmt.walk():
        if isinstance(node, exp.Insert | exp.Update | exp.Delete | exp.Create | exp.Drop):
            raise SqlRejected(f"{node.key.upper()} is not allowed inside a query")
    return "parsed"


class Engine(Protocol):
    dialect: str

    def execute(self, sql: str, *, timeout_s: float, max_rows: int) -> ExecResult: ...

    def tables(self) -> list[tuple[str, str]]:
        """(table name, CREATE statement) for every user table."""
        ...

    def sample_rows(self, table: str, n: int) -> tuple[list[str], list[tuple[Any, ...]]]: ...

    def columns(self, table: str) -> list[tuple[str, str]]:
        """(column name, declared type) in table order."""
        ...

    def foreign_keys(self) -> list[tuple[str, str, str, str]]:
        """(table, column, referenced table, referenced column) declared in the database."""
        ...

    def distinct_values(self, table: str, column: str, limit: int) -> tuple[list[str], bool]:
        """Up to ``limit`` distinct non-null text values; True if there were more."""
        ...


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _fetch(cursor: Any, max_rows: int) -> tuple[list[str], list[tuple[Any, ...]], bool]:
    columns = [d[0] for d in cursor.description or []]
    rows = [tuple(r) for r in cursor.fetchmany(max_rows + 1)]
    truncated = len(rows) > max_rows
    return columns, rows[:max_rows], truncated


class SQLiteEngine:
    dialect = "sqlite"

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).resolve()
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        self._uri = f"{self.path.as_uri()}?mode=ro"

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self._uri, uri=True, check_same_thread=False)
        con.execute("PRAGMA query_only = ON")
        return con

    def execute(self, sql: str, *, timeout_s: float = 30.0, max_rows: int = 10_000) -> ExecResult:
        start = time.perf_counter()
        try:
            validation = validate_sql(sql, self.dialect)
        except SqlRejected as e:
            return ExecResult(error=str(e), error_kind="rejected")
        deadline = start + timeout_s
        con = self._connect()
        # Called every N VM instructions; a non-zero return aborts the query.
        con.set_progress_handler(lambda: int(time.perf_counter() > deadline), 10_000)
        try:
            columns, rows, truncated = _fetch(con.execute(sql), max_rows)
            return ExecResult(
                columns, rows, truncated=truncated, elapsed_ms=_ms(start), validation=validation
            )
        except sqlite3.OperationalError as e:
            kind: ErrorKind = "timeout" if str(e) == "interrupted" else "db_error"
            msg = f"timed out after {timeout_s}s" if kind == "timeout" else str(e)
            return ExecResult(
                error=msg, error_kind=kind, elapsed_ms=_ms(start), validation=validation
            )
        except sqlite3.Error as e:
            return ExecResult(
                error=str(e), error_kind="db_error", elapsed_ms=_ms(start), validation=validation
            )
        finally:
            con.close()

    def tables(self) -> list[tuple[str, str]]:
        con = self._connect()
        try:
            return con.execute(
                "SELECT name, sql FROM sqlite_master WHERE type = 'table'"
                " AND name NOT LIKE 'sqlite_%' ORDER BY rowid"
            ).fetchall()
        finally:
            con.close()

    def sample_rows(self, table: str, n: int) -> tuple[list[str], list[tuple[Any, ...]]]:
        con = self._connect()
        try:
            quoted = '"' + table.replace('"', '""') + '"'
            columns, rows, _ = _fetch(con.execute(f"SELECT * FROM {quoted} LIMIT {int(n)}"), n)
            return columns, rows
        finally:
            con.close()

    def columns(self, table: str) -> list[tuple[str, str]]:
        con = self._connect()
        try:
            return [(r[1], r[2] or "") for r in con.execute(f"PRAGMA table_info({_quote(table)})")]
        finally:
            con.close()

    def foreign_keys(self) -> list[tuple[str, str, str, str]]:
        con = self._connect()
        try:
            out = []
            for table, _ in self.tables():
                for row in con.execute(f"PRAGMA foreign_key_list({_quote(table)})"):
                    ref_table, from_col, to_col = row[2], row[3], row[4]
                    if to_col is None:  # references the primary key implicitly
                        pk = [
                            r[1]
                            for r in con.execute(f"PRAGMA table_info({_quote(ref_table)})")
                            if r[5]
                        ]
                        to_col = pk[0] if pk else None
                    if to_col is not None:
                        out.append((table, from_col, ref_table, to_col))
            return out
        finally:
            con.close()

    def distinct_values(self, table: str, column: str, limit: int) -> tuple[list[str], bool]:
        con = self._connect()
        try:
            rows = con.execute(
                f"SELECT DISTINCT {_quote(column)} FROM {_quote(table)} "
                f"WHERE {_quote(column)} IS NOT NULL LIMIT {int(limit) + 1}"
            ).fetchall()
            values = [str(r[0]) for r in rows]
            return values[:limit], len(values) > limit
        finally:
            con.close()


class DuckDBEngine:
    dialect = "duckdb"

    def __init__(self, path: str | Path, *, memory_limit: str = "2GB", threads: int = 4) -> None:
        self.path = Path(path).resolve()
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        self._con = duckdb.connect(
            str(self.path),
            read_only=True,
            config={
                "enable_external_access": False,
                "memory_limit": memory_limit,
                "threads": threads,
                "lock_configuration": True,
            },
        )
        self._lock = threading.Lock()

    def execute(self, sql: str, *, timeout_s: float = 30.0, max_rows: int = 10_000) -> ExecResult:
        start = time.perf_counter()
        try:
            validation = validate_sql(sql, self.dialect)
        except SqlRejected as e:
            return ExecResult(error=str(e), error_kind="rejected")
        with self._lock:
            cur = self._con.cursor()
        timed_out = threading.Event()

        def interrupt() -> None:
            timed_out.set()
            cur.interrupt()

        timer = threading.Timer(timeout_s, interrupt)
        timer.start()
        try:
            columns, rows, truncated = _fetch(cur.execute(sql), max_rows)
            return ExecResult(
                columns, rows, truncated=truncated, elapsed_ms=_ms(start), validation=validation
            )
        except duckdb.Error as e:
            if timed_out.is_set():
                return ExecResult(
                    error=f"timed out after {timeout_s}s",
                    error_kind="timeout",
                    elapsed_ms=_ms(start),
                    validation=validation,
                )
            return ExecResult(
                error=str(e).splitlines()[0][:500] if str(e) else type(e).__name__,
                error_kind="db_error",
                elapsed_ms=_ms(start),
                validation=validation,
            )
        finally:
            timer.cancel()
            cur.close()

    def tables(self) -> list[tuple[str, str]]:
        with self._lock:
            return self._con.execute(
                "SELECT table_name, sql FROM duckdb_tables() WHERE NOT internal ORDER BY table_name"
            ).fetchall()

    def sample_rows(self, table: str, n: int) -> tuple[list[str], list[tuple[Any, ...]]]:
        with self._lock:
            cur = self._con.cursor()
        try:
            quoted = '"' + table.replace('"', '""') + '"'
            columns, rows, _ = _fetch(cur.execute(f"SELECT * FROM {quoted} LIMIT {int(n)}"), n)
            return columns, rows
        finally:
            cur.close()

    def _query(self, sql: str, params: list[Any] | None = None) -> list[tuple[Any, ...]]:
        with self._lock:
            cur = self._con.cursor()
        try:
            return cur.execute(sql, params or []).fetchall()
        finally:
            cur.close()

    def columns(self, table: str) -> list[tuple[str, str]]:
        return [
            (r[0], r[1])
            for r in self._query(
                "SELECT column_name, data_type FROM duckdb_columns() WHERE table_name = ? "
                "AND NOT internal ORDER BY column_index",
                [table],
            )
        ]

    def foreign_keys(self) -> list[tuple[str, str, str, str]]:
        out = []
        for table, cols, ref_table, ref_cols in self._query(
            "SELECT table_name, constraint_column_names, referenced_table, referenced_column_names "
            "FROM duckdb_constraints() WHERE constraint_type = 'FOREIGN KEY'"
        ):
            out += [(table, c, ref_table, rc) for c, rc in zip(cols, ref_cols, strict=True)]
        return out

    def distinct_values(self, table: str, column: str, limit: int) -> tuple[list[str], bool]:
        rows = self._query(
            f"SELECT DISTINCT {_quote(column)} FROM {_quote(table)} "
            f"WHERE {_quote(column)} IS NOT NULL LIMIT {int(limit) + 1}"
        )
        values = [str(r[0]) for r in rows]
        return values[:limit], len(values) > limit

    def close(self) -> None:
        self._con.close()


def open_engine(kind: str, path: str | Path) -> SQLiteEngine | DuckDBEngine:
    if kind == "sqlite":
        return SQLiteEngine(path)
    if kind == "duckdb":
        return DuckDBEngine(path)
    raise ValueError(f"unknown engine {kind!r}")


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)
