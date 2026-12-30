"""Which tables and columns does a SQL query reference? Used to score schema linking.

sqlglot qualifies the query against the real schema (resolving aliases like ``T1.x`` and
unqualified columns), then every column is mapped back to its source table. Names are compared
lower-cased because SQLite identifiers are case-insensitive.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.scope import traverse_scope

from text2sql.semantic import SemanticLayer


@dataclass
class SqlRefs:
    tables: set[str] = field(default_factory=set)
    columns: set[str] = field(default_factory=set)  # "table.column", lower-case
    ok: bool = True
    error: str | None = None


def sql_refs(sql: str, dialect: str, layer: SemanticLayer) -> SqlRefs:
    columns_by_table = {
        t.name.lower(): {c.name.lower(): (c.type or "TEXT") for c in t.columns.values()}
        for t in layer.tables.values()
    }
    known = {t: set(cols) for t, cols in columns_by_table.items()}
    schema: dict[str, object] = dict(columns_by_table)
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
        tree = qualify(
            tree,
            schema=schema,
            dialect=dialect,
            validate_qualify_columns=False,
            identify=False,
        )
    except SqlglotError as e:
        return SqlRefs(ok=False, error=str(e)[:200])
    refs = SqlRefs()
    for scope in traverse_scope(tree):
        for source in scope.sources.values():
            if isinstance(source, exp.Table) and source.name.lower() in known:
                refs.tables.add(source.name.lower())
        for column in scope.columns:
            source = scope.sources.get(column.table)
            if isinstance(source, exp.Table):
                t, c = source.name.lower(), column.name.lower()
                if t in known and c in known[t]:
                    refs.columns.add(f"{t}.{c}")
    return refs
