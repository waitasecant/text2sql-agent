from decimal import Decimal

import pytest

from text2sql.compare import bird_official_match, is_ordered, normalize_value, strict_match

GOLD = [("a", 1), ("b", 2)]


@pytest.mark.parametrize(
    ("pred", "gold", "ordered", "strict", "reason", "bird"),
    [
        pytest.param(GOLD, GOLD, False, True, "match", True, id="identical"),
        pytest.param(GOLD[::-1], GOLD, False, True, "match", True, id="row-order-ignored"),
        pytest.param(GOLD[::-1], GOLD, True, False, "order", True, id="row-order-when-ordered"),
        pytest.param(
            [("a", 1), ("a", 1)],
            [("a", 1)],
            False,
            False,
            "row_count",
            True,
            id="duplicates-count-in-strict",
        ),
        pytest.param(
            [(1, "a"), (2, "b")], GOLD, False, True, "match_permuted", False, id="columns-swapped"
        ),
        pytest.param(
            [(1, "a"), (2, "b")],
            GOLD,
            True,
            True,
            "match_permuted",
            False,
            id="columns-swapped-ordered",
        ),
        pytest.param(
            [(2, "b"), (1, "a")],
            GOLD,
            True,
            False,
            "order",
            False,
            id="columns-swapped-wrong-order",
        ),
        pytest.param(
            [("a", 1, 0), ("b", 2, 0)], GOLD, False, False, "column_count", False, id="extra-column"
        ),
        pytest.param([], [], False, True, "match", True, id="both-empty"),
        pytest.param([], GOLD, False, False, "row_count", False, id="pred-empty"),
        pytest.param([("a", 1), ("b", 3)], GOLD, False, False, "values", False, id="wrong-value"),
        pytest.param([(0.1 + 0.2,)], [(0.3,)], False, True, "match", False, id="float-noise"),
        pytest.param([(0.30001,)], [(0.3,)], False, False, "values", False, id="float-real-diff"),
        pytest.param([(3.0,)], [(3,)], False, True, "match", True, id="int-vs-integral-float"),
        pytest.param([(Decimal("2.50"),)], [(2.5,)], False, True, "match", True, id="decimal"),
        pytest.param([(None, 1)], [(None, 1)], False, True, "match", True, id="nulls"),
        pytest.param([(None,)], [(0,)], False, False, "values", False, id="null-is-not-zero"),
        pytest.param([("1",)], [(1,)], False, False, "values", False, id="string-is-not-int"),
    ],
)
def test_compare(pred, gold, ordered, strict, reason, bird) -> None:
    result = strict_match(pred, gold, ordered=ordered)
    assert (result.match, result.reason) == (strict, reason)
    assert bird_official_match(pred, gold) is bird


def test_permutation_search_handles_identical_columns() -> None:
    gold = [(1, 1, "x"), (2, 2, "y")]
    pred = [("x", 1, 1), ("y", 2, 2)]
    assert strict_match(pred, gold, ordered=True).match


def test_nan_equals_nan() -> None:
    assert normalize_value(float("nan")) == normalize_value(float("nan"))


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        ("SELECT a FROM t ORDER BY a", True),
        ("SELECT a FROM t ORDER BY a DESC LIMIT 1", True),
        ("SELECT a FROM (SELECT a FROM t ORDER BY a) AS s", False),
        ("SELECT a FROM t UNION SELECT a FROM u ORDER BY a", True),
        ("WITH c AS (SELECT a FROM t ORDER BY a) SELECT a FROM c", False),
        ("SELECT a FROM t", False),
        ("not sql at all (", False),
    ],
)
def test_is_ordered(sql: str, expected: bool) -> None:
    assert is_ordered(sql, "sqlite") is expected
