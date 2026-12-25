"""Execution-accuracy comparison of a predicted result set against the gold result set.

Two modes, reported side by side:

``bird_official``
    ``set(pred) == set(gold)``, exactly what BIRD's evaluation script does, so numbers are
    comparable with the leaderboard. Ignores row order and duplicates; column order matters;
    floats must be bit-identical.

``strict``
    What P3 uses as its RL reward, so it errs towards "the answer really is the same":
    duplicates count (multiset), row order counts when the gold query has a top-level ORDER BY,
    floats are compared to ``FLOAT_SIG_DIGITS`` significant digits, and the predicted columns may
    be a permutation of the gold columns ("name, age" vs "age, name").

Known limitation (both modes): when the gold ORDER BY has ties, a different but equally valid
tie order (or a different row picked by LIMIT 1) is scored as wrong. BIRD ships
``dev_tied_append.json`` with tie-aware gold SQL for 42 such questions.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Literal

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError, TokenError

Row = tuple[Any, ...]
Reason = Literal[
    "match",
    "match_permuted",
    "column_count",
    "row_count",
    "values",
    "order",
]

FLOAT_SIG_DIGITS = 9
MAX_PERMUTATIONS = 1_000


@dataclass(frozen=True)
class CompareResult:
    match: bool
    reason: Reason


def bird_official_match(pred: Sequence[Row], gold: Sequence[Row]) -> bool:
    return set(pred) == set(gold)


def normalize_value(v: Any) -> Any:
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, Decimal):
        v = float(v)
    if isinstance(v, float):
        if math.isnan(v):
            return "NaN"
        if math.isinf(v) or v == 0.0:
            return v
        rounded = float(f"{v:.{FLOAT_SIG_DIGITS}g}")
        return int(rounded) if rounded.is_integer() else rounded
    return v


def _normalize(rows: Sequence[Row]) -> list[Row]:
    return [tuple(normalize_value(v) for v in row) for row in rows]


def _equal(pred: list[Row], gold: list[Row], ordered: bool) -> bool:
    return pred == gold if ordered else Counter(pred) == Counter(gold)


def _column_permutations(pred: list[Row], gold: list[Row], ncols: int) -> Iterator[list[int]]:
    """Yield mappings perm[j] = pred column for gold column j, pruned by column contents."""
    pred_cols = [Counter(r[i] for r in pred) for i in range(ncols)]
    gold_cols = [Counter(r[j] for r in gold) for j in range(ncols)]
    candidates = [[i for i in range(ncols) if pred_cols[i] == gold_cols[j]] for j in range(ncols)]
    if any(not c for c in candidates):
        return
    perm: list[int] = []
    used: set[int] = set()

    def backtrack(j: int) -> Iterator[list[int]]:
        if j == ncols:
            yield list(perm)
            return
        for i in candidates[j]:
            if i not in used:
                used.add(i)
                perm.append(i)
                yield from backtrack(j + 1)
                perm.pop()
                used.discard(i)

    yield from backtrack(0)


def strict_match(pred: Sequence[Row], gold: Sequence[Row], *, ordered: bool) -> CompareResult:
    p, g = _normalize(pred), _normalize(gold)
    if not p and not g:
        return CompareResult(True, "match")
    if len(p) != len(g):
        return CompareResult(False, "row_count")
    ncols = len(g[0])
    if any(len(r) != ncols for r in p):
        return CompareResult(False, "column_count")
    if _equal(p, g, ordered):
        return CompareResult(True, "match")
    if ordered and Counter(p) == Counter(g):
        return CompareResult(False, "order")
    for k, perm in enumerate(_column_permutations(p, g, ncols)):
        if k >= MAX_PERMUTATIONS:
            break
        if perm == list(range(ncols)):
            continue
        permuted = [tuple(r[i] for i in perm) for r in p]
        if _equal(permuted, g, ordered):
            return CompareResult(True, "match_permuted")
        if ordered and Counter(permuted) == Counter(g):
            return CompareResult(False, "order")
    return CompareResult(False, "values")


def is_ordered(sql: str, dialect: str) -> bool:
    """True if the outermost query has ORDER BY (so row order is part of the answer)."""
    try:
        statements = [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
    except (ParseError, TokenError):
        return False
    if len(statements) != 1:
        return False
    stmt = statements[0]
    return isinstance(stmt, exp.Query) and stmt.args.get("order") is not None
