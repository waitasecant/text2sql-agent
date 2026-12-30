"""Render a database schema for the prompt.

``render_schema``: the M1 baseline, CREATE TABLE statements plus a few example rows (Rajkumar et
al., 2022). Example rows show value formats (e.g. 'CA' vs 'California').

``render_semantic``: M2. A slice of the semantic layer: chosen tables and columns with their
descriptions as SQL comments, example rows for those columns, join paths, business definitions,
and stored values that match phrases in the question.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from text2sql.engines import Engine
from text2sql.linking import ValueMatch
from text2sql.semantic import ForeignKey, GlossaryTerm, SemanticLayer

_SIMPLE_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _cell(v: Any, max_chars: int) -> str:
    if v is None:
        return "NULL"
    if isinstance(v, bytes):
        return f"<{len(v)} bytes>"
    s = str(v).replace("\n", " ").replace("\t", " ")
    return s if len(s) <= max_chars else s[: max_chars - 3] + "..."


def render_schema(engine: Engine, *, sample_rows: int = 3, max_value_chars: int = 40) -> str:
    parts: list[str] = []
    for name, ddl in engine.tables():
        block = ddl.strip().rstrip(";") + ";"
        if sample_rows > 0:
            columns, rows = engine.sample_rows(name, sample_rows)
            if rows:
                lines = ["\t".join(columns)]
                lines += ["\t".join(_cell(v, max_value_chars) for v in r) for r in rows]
                block += f"\n/* {len(rows)} example rows from {name}:\n" + "\n".join(lines) + "\n*/"
        parts.append(block)
    return "\n\n".join(parts)


def quote_ident(name: str) -> str:
    return name if _SIMPLE_IDENT.match(name) else '"' + name.replace('"', '""') + '"'


def _comment(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def render_semantic(
    layer: SemanticLayer,
    engine: Engine,
    *,
    tables: dict[str, list[str]] | None = None,
    foreign_keys: Sequence[ForeignKey] | None = None,
    terms: Sequence[GlossaryTerm] | None = None,
    values: Sequence[ValueMatch] | None = None,
    sample_rows: int = 3,
    max_value_chars: int = 40,
    max_comment_chars: int = 160,
    describe: bool = True,
) -> str:
    """Render ``tables`` (table -> columns); None means every table and column.

    ``describe=False`` drops table/column descriptions (plain CREATE TABLE + example rows),
    keeping join paths, definitions and matched values: for models that do worse with more
    text in the prompt.
    """
    chosen = tables or {t.name: list(t.columns) for t in layer.tables.values()}
    fks = list(layer.foreign_keys if foreign_keys is None else foreign_keys)
    if tables is None:
        terms = layer.glossary if terms is None else terms
    blocks: list[str] = []
    for tname, cols in chosen.items():
        table = layer.tables[tname]
        lines = []
        if describe and table.description:
            lines.append(f"-- {_comment(table.description, 300)}")
        lines.append(f"CREATE TABLE {quote_ident(tname)} (")
        defs = []
        for cname in cols:
            col = table.columns[cname]
            note = col.description if describe else ""
            if describe and col.values:
                note = f"{note}; values: {col.values}" if note else f"values: {col.values}"
            d = f"  {quote_ident(cname)} {col.type or ''}".rstrip()
            defs.append((d, _comment(note, max_comment_chars) if note else ""))
        for i, (d, note) in enumerate(defs):
            sep = "," if i < len(defs) - 1 else ""
            lines.append(f"{d}{sep}" + (f" -- {note}" if note else ""))
        lines.append(");")
        if sample_rows > 0:
            all_cols, rows = engine.sample_rows(tname, sample_rows)
            idx = [all_cols.index(c) for c in cols if c in all_cols]
            if rows and idx:
                sample = ["\t".join(all_cols[i] for i in idx)]
                sample += ["\t".join(_cell(r[i], max_value_chars) for i in idx) for r in rows]
                lines.append(f"/* {len(rows)} example rows:\n" + "\n".join(sample) + "\n*/")
        blocks.append("\n".join(lines))
    out = "\n\n".join(blocks)
    joins = [fk for fk in fks if fk.table in chosen and fk.ref_table in chosen]
    if joins:
        out += "\n\nJoin paths:\n" + "\n".join(
            f"- {quote_ident(fk.table)}.{quote_ident(fk.column)} = "
            f"{quote_ident(fk.ref_table)}.{quote_ident(fk.ref_column)}"
            for fk in joins
        )
    if terms:
        out += "\n\nBusiness definitions (follow these):\n" + "\n".join(
            f"- {g.term}: {g.definition}" for g in terms
        )
    if values:
        out += "\n\nStored values matching words in the question:\n" + "\n".join(
            f"- {quote_ident(v.table)}.{quote_ident(v.column)} = '{v.value}'" for v in values
        )
    return out
