"""Semantic layer: what the data *means*, on top of what the schema *is*.

A layer starts from the live database (tables, columns, types, declared foreign keys) and is
overlaid with curated YAML: table/column descriptions, value meanings, extra join rules, and a
business glossary. The linker searches it; the prompt renders the relevant slice of it.

YAML overlay format:

    database: tpcds
    description: ...
    tables:
      store_sales:
        description: ...
        columns:
          ss_net_paid: {description: ..., values: ...}
    foreign_key_rules:            # column-name suffix -> referenced column
      _date_sk: date_dim.d_date_sk
    foreign_keys:                 # explicit extra joins
      - store_sales.ss_sold_date_sk -> date_dim.d_date_sk
    glossary:
      - term: revenue
        synonyms: [sales]
        definition: Sum of net paid before tax ...
        columns: [store_sales.ss_net_paid]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from text2sql.engines import Engine


@dataclass
class ColumnInfo:
    table: str
    name: str
    type: str = ""
    description: str = ""
    values: str = ""

    @property
    def ref(self) -> str:
        return f"{self.table}.{self.name}"


@dataclass
class TableInfo:
    name: str
    description: str = ""
    columns: dict[str, ColumnInfo] = field(default_factory=dict)


@dataclass(frozen=True)
class ForeignKey:
    table: str
    column: str
    ref_table: str
    ref_column: str

    def __str__(self) -> str:
        return f"{self.table}.{self.column} -> {self.ref_table}.{self.ref_column}"


@dataclass
class GlossaryTerm:
    term: str
    definition: str
    synonyms: list[str] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)  # "table.column" refs
    patterns: list[str] = field(default_factory=list)  # regexes that always trigger this term

    @property
    def tables(self) -> set[str]:
        return {c.split(".", 1)[0] for c in self.columns}


@dataclass
class SemanticLayer:
    database: str
    description: str = ""
    tables: dict[str, TableInfo] = field(default_factory=dict)
    foreign_keys: list[ForeignKey] = field(default_factory=list)
    glossary: list[GlossaryTerm] = field(default_factory=list)

    @classmethod
    def from_engine(cls, engine: Engine, database: str) -> SemanticLayer:
        layer = cls(database=database)
        for name, _ in engine.tables():
            table = TableInfo(name)
            for col, typ in engine.columns(name):
                table.columns[col] = ColumnInfo(name, col, typ)
            layer.tables[name] = table
        for t, c, rt, rc in engine.foreign_keys():
            fk = layer._resolve_fk(t, c, rt, rc)
            if fk is not None and fk not in layer.foreign_keys:
                layer.foreign_keys.append(fk)
        return layer

    @classmethod
    def load(cls, engine: Engine, database: str, overlay: str | Path | None) -> SemanticLayer:
        layer = cls.from_engine(engine, database)
        if overlay is not None and Path(overlay).exists():
            layer.apply_overlay(yaml.safe_load(Path(overlay).read_text(encoding="utf-8")) or {})
        return layer

    # Case-insensitive lookups: SQLite identifiers are case-insensitive and BIRD's metadata
    # doesn't always match the declared case.
    def find_table(self, name: str) -> TableInfo | None:
        if name in self.tables:
            return self.tables[name]
        lowered = name.strip().lower()
        return next((t for n, t in self.tables.items() if n.lower() == lowered), None)

    def find_column(self, table: str, column: str) -> ColumnInfo | None:
        t = self.find_table(table)
        if t is None:
            return None
        if column in t.columns:
            return t.columns[column]
        lowered = column.strip().lower()
        return next((c for n, c in t.columns.items() if n.lower() == lowered), None)

    def _resolve_fk(self, t: str, c: str, rt: str, rc: str) -> ForeignKey | None:
        col, ref = self.find_column(t, c), self.find_column(rt, rc)
        if col is None or ref is None:
            return None
        return ForeignKey(col.table, col.name, ref.table, ref.name)

    def apply_overlay(self, data: dict[str, Any]) -> None:
        self.description = data.get("description", self.description) or ""
        for tname, tdata in (data.get("tables") or {}).items():
            table = self.find_table(tname)
            if table is None:
                raise ValueError(f"{self.database}: overlay describes unknown table {tname!r}")
            table.description = (tdata or {}).get("description", table.description) or ""
            for cname, cdata in ((tdata or {}).get("columns") or {}).items():
                col = self.find_column(table.name, cname)
                if col is None:
                    raise ValueError(f"{self.database}: unknown column {tname}.{cname}")
                if isinstance(cdata, str):
                    cdata = {"description": cdata}
                col.description = cdata.get("description", col.description) or ""
                col.values = cdata.get("values", col.values) or ""
        for suffix, target in (data.get("foreign_key_rules") or {}).items():
            rt, rc = target.split(".", 1)
            for table in self.tables.values():
                for col in table.columns.values():
                    if col.name.endswith(suffix) and table.name != rt:
                        self._add_fk(table.name, col.name, rt, rc)
        for spec in data.get("foreign_keys") or []:
            left, right = (s.strip() for s in spec.split("->"))
            t, c = left.split(".", 1)
            rt, rc = right.split(".", 1)
            self._add_fk(t, c, rt, rc)
        for g in data.get("glossary") or []:
            term = GlossaryTerm(
                term=g["term"],
                definition=" ".join(str(g["definition"]).split()),
                synonyms=list(g.get("synonyms") or []),
                columns=list(g.get("columns") or []),
                patterns=list(g.get("patterns") or []),
            )
            for ref in term.columns:
                t, c = ref.split(".", 1)
                if self.find_column(t, c) is None:
                    raise ValueError(f"{self.database}: glossary {term.term!r} -> unknown {ref}")
            self.glossary.append(term)

    def _add_fk(self, t: str, c: str, rt: str, rc: str) -> None:
        fk = self._resolve_fk(t, c, rt, rc)
        if fk is None:
            raise ValueError(f"{self.database}: bad foreign key {t}.{c} -> {rt}.{rc}")
        if fk not in self.foreign_keys:
            self.foreign_keys.append(fk)

    def columns(self) -> list[ColumnInfo]:
        return [c for t in self.tables.values() for c in t.columns.values()]

    def to_overlay(self) -> dict[str, Any]:
        """Descriptions only (structure comes from the database); for generated layers."""
        tables: dict[str, Any] = {}
        for t in self.tables.values():
            cols = {
                c.name: {
                    k: v for k, v in (("description", c.description), ("values", c.values)) if v
                }
                for c in t.columns.values()
                if c.description or c.values
            }
            entry: dict[str, Any] = {}
            if t.description:
                entry["description"] = t.description
            if cols:
                entry["columns"] = cols
            if entry:
                tables[t.name] = entry
        return {"database": self.database, "description": self.description, "tables": tables}
