"""Statistics for comparing eval runs.

Evals are samples: a 3-point gain on 300 cases can be noise. Report a CI on every number,
and compare runs *paired* on the same cases, which removes between-case variance.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class Estimate:
    mean: float
    lo: float
    hi: float
    n: int


def bootstrap_ci(
    values: ArrayLike, *, n_resamples: int = 10_000, alpha: float = 0.05, seed: int = 0
) -> Estimate:
    """Percentile bootstrap CI for the mean."""
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        return Estimate(math.nan, math.nan, math.nan, 0)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, size=(n_resamples, x.size))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return Estimate(float(x.mean()), float(lo), float(hi), int(x.size))


def paired_bootstrap_diff(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Estimate:
    """CI for mean(b - a), resampling cases (pairs) together."""
    if len(a) != len(b):
        raise ValueError("paired samples must have equal length")
    return bootstrap_ci(
        np.asarray(b, dtype=float) - np.asarray(a, dtype=float),
        n_resamples=n_resamples,
        alpha=alpha,
        seed=seed,
    )


@dataclass(frozen=True)
class McNemar:
    only_a: int  # a passed, b failed
    only_b: int  # a failed, b passed
    p_value: float


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> McNemar:
    """Exact (binomial) McNemar test on paired pass/fail outcomes.

    Only discordant pairs carry information: under H0 each is equally likely to favour a or b.
    """
    if len(a) != len(b):
        raise ValueError("paired samples must have equal length")
    only_a = sum(1 for x, y in zip(a, b, strict=True) if x and not y)
    only_b = sum(1 for x, y in zip(a, b, strict=True) if y and not x)
    n = only_a + only_b
    if n == 0:
        return McNemar(only_a, only_b, 1.0)
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return McNemar(only_a, only_b, min(1.0, 2 * tail))
