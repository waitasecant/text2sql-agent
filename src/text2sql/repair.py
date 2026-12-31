"""Self-correction (M4): detect a suspicious execution result, then repair the SQL.

Feedback comes from the database, never from the model judging itself:
- ``diagnose`` fires on an execution error, an empty result, or a result that is all NULL.
- ``fix_column_qualifier`` repairs the most common small-model error without a model call:
  ``no such column: T1.x`` where ``x`` lives on exactly one other table in the query, so the
  qualifier just points at the wrong alias.
- ``column_hint`` turns "no such column" into a specific instruction for the model: which
  tables have that column, what they are aliased as in the query, and how they join.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from typing import Literal

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from text2sql.engines import ExecResult
from text2sql.semantic import SemanticLayer

Check = Literal["error", "empty", "all_null"]
# Not "null": YAML would parse a bare null in a config list as None.
CHECKS: tuple[Check, ...] = ("error", "empty", "all_null")

# SQLite: "no such column: T1.x" / "no such column: x".
# DuckDB: 'Table "t1" does not have a column named "x"' / 'Referenced column "x" not found'.
_MISSING_COLUMN = [
    re.compile(r"no such column:\s*(?:(?P<q>[\w$]+)\.)?(?P<c>[\w$]+)", re.I),
    re.compile(r'Table "(?P<q>[^"]+)" does not have a column named "(?P<c>[^"]+)"', re.I),
    re.compile(r'Referenced column "(?P<c>[^"]+)" not found', re.I),
]


@dataclass
class Issue:
    kind: Check
    message: str


@dataclass
class MissingColumn:
    column: str
    qualifier: str | None


def diagnose(pred: ExecResult, checks: tuple[Check, ...] | list[Check]) -> Issue | None:
    if not pred.ok:
        return Issue("error", pred.error or "unknown error") if "error" in checks else None
    if not pred.rows:
        if "empty" in checks:
            return Issue("empty", "The query ran without error but returned no rows.")
        return None
    if "all_null" in checks and all(v is None for row in pred.rows for v in row):
        return Issue("all_null", "The query ran but every value in the result is NULL.")
    return None


def missing_column(error: str) -> MissingColumn | None:
    for pattern in _MISSING_COLUMN:
        m = pattern.search(error)
        if m:
            groups = m.groupdict()
            return MissingColumn(column=groups["c"], qualifier=groups.get("q"))
    return None


def query_tables(sql: str, dialect: str) -> dict[str, str] | None:
    """Alias (or bare table name) as written -> lower-cased table name, for every table used."""
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except SqlglotError:
        return None
    aliases: dict[str, str] = {}
    for table in tree.find_all(exp.Table):
        aliases[table.alias or table.name] = table.name.lower()
    return aliases


def _tables_with_column(layer: SemanticLayer, column: str) -> list[str]:
    col = column.lower()
    return sorted(t.name for t in layer.tables.values() if any(c.lower() == col for c in t.columns))


def fix_column_qualifier(sql: str, error: str, layer: SemanticLayer, dialect: str) -> str | None:
    """Point ``alias.column`` at the only table in the query that has ``column``.

    Returns the fixed SQL, or None when the fix isn't unambiguous: unqualified column, column
    missing from every table in the query, or present on more than one of them.
    """
    missing = missing_column(error)
    if missing is None or missing.qualifier is None:
        return None
    aliases = query_tables(sql, dialect)
    if not aliases:
        return None
    owners = {t.lower() for t in _tables_with_column(layer, missing.column)}
    candidates = sorted({a for a, t in aliases.items() if t in owners})
    if len(candidates) != 1 or candidates[0].lower() == missing.qualifier.lower():
        return None
    q, c = re.escape(missing.qualifier), re.escape(missing.column)
    # alias.column, with optional "", `` or [] quoting on either part.
    pattern = re.compile(
        rf'(?<![\w$"`\]])(["`\[]?){q}(["`\]]?)(\s*\.\s*)(["`\[]?{c}["`\]]?)(?![\w$])', re.I
    )
    fixed, n = pattern.subn(lambda m: f"{m[1]}{candidates[0]}{m[2]}{m[3]}{m[4]}", sql)
    return fixed if n else None


def _join_path(layer: SemanticLayer, a: str, b: str) -> str | None:
    for fk in layer.foreign_keys:
        if {fk.table.lower(), fk.ref_table.lower()} == {a.lower(), b.lower()}:
            return f"{fk.table}.{fk.column} = {fk.ref_table}.{fk.ref_column}"
    return None


def column_hint(sql: str, error: str, layer: SemanticLayer, dialect: str) -> str | None:
    """A specific, schema-grounded explanation of a "no such column" error."""
    missing = missing_column(error)
    if missing is None:
        return None
    owners = _tables_with_column(layer, missing.column)
    aliases = query_tables(sql, dialect) or {}
    if not owners:
        names = [f"{t.name}.{c}" for t in layer.tables.values() for c in t.columns]
        close = difflib.get_close_matches(
            missing.column.lower(), [n.split(".", 1)[1].lower() for n in names], n=5, cutoff=0.6
        )
        similar = [n for n in names if n.split(".", 1)[1].lower() in close][:5]
        text = f"No table in this database has a column named `{missing.column}`."
        if similar:
            text += " Similar columns: " + ", ".join(f"`{s}`" for s in similar) + "."
        return text
    parts = []
    for owner in owners:
        in_query = [a for a, t in aliases.items() if t == owner.lower()]
        if in_query:
            parts.append(f"`{owner}` (in your query as `{in_query[0]}`)")
        else:
            parts.append(f"`{owner}` (not in your query yet)")
    text = f"Column `{missing.column}` exists in " + ", ".join(parts) + "."
    by_lower = {a.lower(): t for a, t in aliases.items()}
    if missing.qualifier and missing.qualifier.lower() in by_lower:
        wrong = by_lower[missing.qualifier.lower()]
        text += f" `{missing.qualifier}` refers to `{wrong}`, which has no such column."
    query_tables_set = set(aliases.values())
    for owner in owners:
        if owner.lower() not in query_tables_set:
            joins = [j for t in query_tables_set if (j := _join_path(layer, owner, t))]
            if joins:
                text += f" To use `{owner}`, join it on {joins[0]}."
    return text


def repair_feedback(issue: Issue, hint: str | None) -> str:
    if issue.kind == "error":
        text = f"Running this query failed with: {issue.message}"
    else:
        text = issue.message
    if hint:
        text += f"\n{hint}"
    if issue.kind in ("empty", "all_null"):
        text += (
            "\nIf the question expects an answer, check the filter values (exact spelling and"
            " case of stored text, date formats), the join conditions, and whether a filter is"
            " too strict. If this result really is the answer, return the same query."
        )
    return text + "\nWrite the corrected query. Return only the SQL inside a ```sql code block."


def rank(pred: ExecResult) -> int:
    """Higher is better: rows > empty/NULL result > error."""
    if not pred.ok:
        return 0
    if not pred.rows or all(v is None for row in pred.rows for v in row):
        return 1
    return 2
