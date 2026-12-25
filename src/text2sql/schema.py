"""Render a database schema for the prompt: CREATE TABLE statements plus a few example rows.

This is the "CREATE TABLE + 3 rows" format from Rajkumar et al. (2022), a strong zero-shot
baseline. Example rows show value formats (e.g. 'CA' vs 'California'), which helps match
question entities to stored values.
"""

from __future__ import annotations

from typing import Any

from text2sql.engines import Engine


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
