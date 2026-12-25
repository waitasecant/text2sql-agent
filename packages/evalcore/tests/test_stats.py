import pytest
from evalcore.stats import bootstrap_ci, mcnemar_exact, paired_bootstrap_diff


def test_mcnemar_exact_matches_binomial_tail() -> None:
    a = [True] * 1 + [False] * 9 + [True] * 50
    b = [False] * 1 + [True] * 9 + [True] * 50
    m = mcnemar_exact(a, b)
    assert (m.only_a, m.only_b) == (1, 9)
    # P(X <= 1) for X ~ Bin(10, 0.5) is 11/1024; two-sided doubles it.
    assert m.p_value == pytest.approx(2 * 11 / 1024)


def test_mcnemar_no_discordant_pairs() -> None:
    assert mcnemar_exact([True, False], [True, False]).p_value == 1.0


def test_bootstrap_ci_brackets_mean_and_is_deterministic() -> None:
    values = [1.0] * 70 + [0.0] * 30
    e1, e2 = bootstrap_ci(values), bootstrap_ci(values)
    assert e1 == e2
    assert e1.lo < 0.7 < e1.hi
    # Binomial SE at n=100, p=0.7 is ~0.046, so the 95% half-width is ~0.09.
    assert 0.06 < (e1.hi - e1.lo) / 2 < 0.12


def test_paired_diff_has_tight_ci_when_runs_agree_except_a_few_cases() -> None:
    a = [1.0] * 50 + [0.0] * 50
    b = [1.0] * 50 + [0.0] * 45 + [1.0] * 5
    d = paired_bootstrap_diff(a, b)
    assert d.mean == pytest.approx(0.05)
    assert d.lo > 0.0


def test_empty_input() -> None:
    assert bootstrap_ci([]).n == 0
