import sqlite3
from pathlib import Path

import numpy as np
import pytest

from text2sql import linking
from text2sql.engines import SQLiteEngine
from text2sql.linking import SchemaLinker, ValueIndex, split_identifier, tokenize
from text2sql.schema import render_semantic
from text2sql.semantic import SemanticLayer
from text2sql.sqlrefs import sql_refs


@pytest.fixture(autouse=True)
def fake_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Deterministic bag-of-words vectors instead of downloading the embedding model."""

    def embed(texts):
        out = np.zeros((len(texts), 256), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                out[i, hash(tok) % 256] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)

    monkeypatch.setattr(linking, "embed", embed)


@pytest.fixture
def shop(tmp_path: Path) -> SQLiteEngine:
    path = tmp_path / "shop.sqlite"
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE region (region_id INTEGER PRIMARY KEY, region_name TEXT);
        CREATE TABLE customer (customer_id INTEGER PRIMARY KEY, full_name TEXT,
            region_id INTEGER REFERENCES region(region_id));
        CREATE TABLE orders (order_id INTEGER PRIMARY KEY,
            customer_id INTEGER REFERENCES customer(customer_id),
            net_amount REAL, "Order Date" TEXT);
        CREATE TABLE audit_log (id INTEGER PRIMARY KEY, message TEXT);
        INSERT INTO region VALUES (1, 'North America'), (2, 'Europe');
        INSERT INTO customer VALUES (1, 'Ann Sales', 1), (2, 'Many Jones', 2);
        INSERT INTO orders VALUES (1, 1, 10.0, '2024-01-01'), (2, 2, 5.0, '2024-02-01');
        INSERT INTO audit_log VALUES (1, 'x');
        """
    )
    con.commit()
    con.close()
    return SQLiteEngine(path)


OVERLAY = {
    "tables": {
        "orders": {
            "description": "Customer orders.",
            "columns": {"net_amount": {"description": "Net amount paid before tax."}},
        }
    },
    "glossary": [
        {
            "term": "revenue",
            "synonyms": ["sales"],
            "definition": "Sum of net_amount.",
            "columns": ["orders.net_amount"],
            "patterns": [r"\b20\d\d\b"],
        }
    ],
}


def test_identifier_splitting_and_plural_folding() -> None:
    assert split_identifier("CDSCode") == ["cds", "code"]
    assert split_identifier("ss_net_paid") == ["ss", "net", "paid"]
    assert tokenize("top reasons for categories") == ["top", "reason", "category"]


def test_layer_reads_foreign_keys_and_rejects_unknown_columns(shop: SQLiteEngine) -> None:
    layer = SemanticLayer.from_engine(shop, "shop")
    assert {str(fk) for fk in layer.foreign_keys} == {
        "customer.region_id -> region.region_id",
        "orders.customer_id -> customer.customer_id",
    }
    layer.apply_overlay(OVERLAY)
    assert layer.tables["orders"].columns["net_amount"].description.startswith("Net amount")
    with pytest.raises(ValueError, match="unknown column"):
        layer.apply_overlay({"tables": {"orders": {"columns": {"nope": "x"}}}})


def test_value_matching_ignores_common_words_that_are_also_names(shop: SQLiteEngine) -> None:
    layer = SemanticLayer.from_engine(shop, "shop")
    index = ValueIndex(shop, layer)
    matches = index.match("Many customers in North America had sales")
    assert [(m.column, m.value) for m in matches] == [("region_name", "North America")]
    assert [m.value for m in index.match("orders from 'Europe'")] == ["Europe"]


def test_linking_joins_chosen_tables_through_foreign_keys(shop: SQLiteEngine) -> None:
    layer = SemanticLayer.from_engine(shop, "shop")
    layer.apply_overlay(OVERLAY)
    link = SchemaLinker(layer, shop).link("revenue by region name in 2024", top_k=3)
    assert set(link.tables) == {"region", "customer", "orders"}
    assert "audit_log" not in link.tables
    assert {str(fk) for fk in link.foreign_keys} == {str(fk) for fk in layer.foreign_keys}
    assert [g.term for g in link.terms][:1] == ["revenue"]
    gold = sql_refs(
        "SELECT r.region_name, SUM(o.net_amount) FROM orders o JOIN customer c "
        "ON o.customer_id = c.customer_id JOIN region r ON c.region_id = r.region_id GROUP BY 1",
        "sqlite",
        layer,
    )
    assert gold.columns <= link.column_refs()


def test_sql_refs_resolves_aliases_and_quoted_names(shop: SQLiteEngine) -> None:
    layer = SemanticLayer.from_engine(shop, "shop")
    refs = sql_refs(
        'SELECT T1."Order Date" FROM orders AS T1 WHERE net_amount > 1', "sqlite", layer
    )
    assert refs.tables == {"orders"}
    assert refs.columns == {"orders.order date", "orders.net_amount"}


def test_render_semantic_shows_descriptions_joins_and_definitions(shop: SQLiteEngine) -> None:
    layer = SemanticLayer.from_engine(shop, "shop")
    layer.apply_overlay(OVERLAY)
    link = SchemaLinker(layer, shop).link("revenue by region name in 2024", top_k=3)
    text = render_semantic(
        layer, shop, tables=link.tables, foreign_keys=link.foreign_keys, terms=link.terms
    )
    assert "-- Customer orders." in text
    assert (
        "net_amount REAL, -- Net amount paid before tax." in text
        or "net_amount REAL -- Net" in text
    )
    assert "- orders.customer_id = customer.customer_id" in text
    assert "- revenue: Sum of net_amount." in text
    assert "audit_log" not in text
    plain = render_semantic(
        layer,
        shop,
        tables=link.tables,
        foreign_keys=link.foreign_keys,
        terms=link.terms,
        describe=False,
    )
    assert "Customer orders" not in plain and "Net amount paid" not in plain
    assert "- orders.customer_id = customer.customer_id" in plain
