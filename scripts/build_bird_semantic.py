"""Generate BIRD semantic-layer overlays from the column descriptions BIRD ships.

Usage: uv run python scripts/build_bird_semantic.py

Each dev database has database_description/<table>.csv with columns
original_column_name, column_name (expanded name), column_description, data_format,
value_description. Output: data/semantic/bird/<db_id>.yaml (gitignored, derived from BIRD).
"""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path

import yaml

from text2sql.engines import SQLiteEngine
from text2sql.semantic import SemanticLayer

ROOT = Path(__file__).resolve().parents[1]
DB_ROOT = ROOT / "data" / "bird" / "dev" / "dev_databases"
OUT = ROOT / "data" / "semantic" / "bird"


def _read_csv(path: Path) -> list[dict[str, str]]:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError(f"cannot decode {path}")
    return list(csv.DictReader(io.StringIO(text)))


def _clean(s: str | None) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


def build(db_dir: Path) -> tuple[SemanticLayer, int, list[str]]:
    engine = SQLiteEngine(db_dir / f"{db_dir.name}.sqlite")
    layer = SemanticLayer.from_engine(engine, db_dir.name)
    described, unmatched = 0, []
    for csv_path in sorted((db_dir / "database_description").glob("*.csv")):
        table = layer.find_table(csv_path.stem)
        if table is None:
            unmatched.append(csv_path.stem)
            continue
        for row in _read_csv(csv_path):
            col = layer.find_column(table.name, row.get("original_column_name") or "")
            if col is None:
                unmatched.append(f"{table.name}.{_clean(row.get('original_column_name'))}")
                continue
            expanded = _clean(row.get("column_name"))
            desc = _clean(row.get("column_description"))
            parts = []
            if expanded and expanded.lower() != col.name.lower():
                parts.append(expanded)
            if desc and desc.lower() not in {col.name.lower(), expanded.lower()}:
                parts.append(desc)
            col.description = "; ".join(parts)
            col.values = _clean(row.get("value_description"))
            described += bool(col.description or col.values)
    return layer, described, unmatched


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    total_cols = total_described = 0
    for db_dir in sorted(p for p in DB_ROOT.iterdir() if p.is_dir()):
        layer, described, unmatched = build(db_dir)
        n = len(layer.columns())
        total_cols += n
        total_described += described
        (OUT / f"{db_dir.name}.yaml").write_text(
            yaml.safe_dump(layer.to_overlay(), sort_keys=False, allow_unicode=True, width=100),
            encoding="utf-8",
        )
        note = f"  unmatched: {', '.join(unmatched)}" if unmatched else ""
        print(
            f"{db_dir.name:<26} {described:>4}/{n:<4} columns described, "
            f"{len(layer.foreign_keys)} FKs{note}"
        )
    print(f"total: {total_described}/{total_cols} columns described -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
