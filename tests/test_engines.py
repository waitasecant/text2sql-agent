import sqlite3
from pathlib import Path

import duckdb
import pytest

from text2sql.engines import DuckDBEngine, SQLiteEngine

SLOW_SQLITE = (
    "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 1000000000)"
    " SELECT count(*) FROM c"
)
SLOW_DUCKDB = "SELECT count(*) FROM range(1000000000) a, range(1000000000) b"


@pytest.fixture
def sqlite_engine(tmp_path: Path) -> SQLiteEngine:
    path = tmp_path / "t.sqlite"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE t (id INTEGER, name TEXT)")
    con.executemany("INSERT INTO t VALUES (?, ?)", [(i, f"n{i}") for i in range(50)])
    con.commit()
    con.close()
    return SQLiteEngine(path)


@pytest.fixture
def duckdb_engine(tmp_path: Path):
    path = tmp_path / "t.duckdb"
    with duckdb.connect(str(path)) as con:
        con.execute("CREATE TABLE t AS SELECT range AS id, 'n' || range AS name FROM range(50)")
    engine = DuckDBEngine(path)
    yield engine
    engine.close()


@pytest.fixture(params=["sqlite", "duckdb"])
def engine(request, sqlite_engine, duckdb_engine):
    return sqlite_engine if request.param == "sqlite" else duckdb_engine


def test_select_returns_rows_and_columns(engine) -> None:
    r = engine.execute("SELECT id, name FROM t WHERE id < 3 ORDER BY id", timeout_s=5, max_rows=10)
    assert r.ok
    assert r.columns == ["id", "name"]
    assert r.rows == [(0, "n0"), (1, "n1"), (2, "n2")]
    assert r.validation == "parsed"


def test_row_cap_truncates(engine) -> None:
    r = engine.execute("SELECT id FROM t", timeout_s=5, max_rows=10)
    assert r.ok and r.truncated and len(r.rows) == 10


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE t",
        "DELETE FROM t",
        "UPDATE t SET name = 'x'",
        "INSERT INTO t VALUES (1, 'x')",
        "CREATE TABLE u (a INT)",
        "SELECT 1; DROP TABLE t",
        "ATTACH DATABASE 'other.db' AS other",
        "PRAGMA writable_schema = ON",
    ],
)
def test_non_queries_are_rejected_before_execution(engine, sql: str) -> None:
    r = engine.execute(sql, timeout_s=5, max_rows=10)
    assert r.error_kind == "rejected"
    assert engine.execute("SELECT count(*) FROM t", timeout_s=5, max_rows=1).rows == [(50,)]


def test_db_error_is_reported(engine) -> None:
    r = engine.execute("SELECT missing_column FROM t", timeout_s=5, max_rows=10)
    assert r.error_kind == "db_error" and r.error


def test_sqlite_timeout(tmp_path: Path) -> None:
    path = tmp_path / "empty.sqlite"
    sqlite3.connect(path).close()
    engine = SQLiteEngine(path)
    r = engine.execute(SLOW_SQLITE, timeout_s=0.2, max_rows=10)
    assert r.error_kind == "timeout"
    assert r.elapsed_ms < 5_000


def test_duckdb_timeout(duckdb_engine) -> None:
    r = duckdb_engine.execute(SLOW_DUCKDB, timeout_s=0.2, max_rows=10)
    assert r.error_kind == "timeout"
    assert r.elapsed_ms < 5_000


def test_duckdb_blocks_file_access_from_sql(duckdb_engine, tmp_path: Path) -> None:
    secret = tmp_path / "secret.csv"
    secret.write_text("password\nhunter2\n")
    r = duckdb_engine.execute(f"SELECT * FROM read_csv('{secret}')", timeout_s=5, max_rows=10)
    assert r.error_kind == "db_error"
    assert "hunter2" not in str(r.rows)


def test_duckdb_settings_are_locked_even_without_validation(duckdb_engine) -> None:
    with pytest.raises(duckdb.Error):
        duckdb_engine._con.execute("SET enable_external_access = true")


def test_sqlite_connection_is_read_only_even_without_validation(sqlite_engine) -> None:
    con = sqlite_engine._connect()
    with pytest.raises(sqlite3.OperationalError):
        con.execute("DELETE FROM t")
    con.close()


def test_schema_introspection(engine) -> None:
    tables = engine.tables()
    assert [name for name, _ in tables] == ["t"]
    assert "CREATE TABLE" in tables[0][1].upper()
    columns, rows = engine.sample_rows("t", 2)
    assert columns == ["id", "name"] and len(rows) == 2
