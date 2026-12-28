import pytest
from scipy.stats import binomtest

from ctxauth.eval.paired_stats import PairedRates, mcnemar_exact, wilson_95


@pytest.mark.parametrize("count,total", [(0, 1), (0, 100), (1, 1), (13, 1189), (200, 400), (400, 400)])
def test_wilson_matches_scipy(count, total):
    expected = binomtest(count, total).proportion_ci(method="wilson")
    assert wilson_95(count, total) == pytest.approx(tuple(expected))


@pytest.mark.parametrize("a,b", [(0, 0), (1, 1), (5, 0), (3, 10), (100, 800), (600, 594)])
def test_mcnemar_matches_two_sided_binomial_test(a, b):
    expected = binomtest(a, a+b, 0.5).pvalue if a+b else 1.0
    assert mcnemar_exact(a, b) == pytest.approx(expected, abs=0, rel=1e-10)
    assert mcnemar_exact(a, b) == mcnemar_exact(b, a)


def test_paired_statistics_require_consistent_counts_and_eligible_examples():
    assert all(v is None for v in PairedRates(0, 0, 0, 0, 0).summary().values())
    assert PairedRates(100, 25, 20, 7, 2).summary()["delta_pp"] == -5
    with pytest.raises(ValueError):
        PairedRates(3, 1, 1, 0, 1)
    with pytest.raises(ValueError):
        wilson_95(11, 10)
    with pytest.raises(ValueError):
        mcnemar_exact(-1, 1)
