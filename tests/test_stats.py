import numpy as np

from evirca import stats


def test_benjamini_hochberg_rejects_smallest_pvalues():
    p = np.array([0.205, 0.001, 0.06, 0.008, 0.039, 0.041, 0.042, 0.074, 0.212, 0.216])
    rejected = stats.benjamini_hochberg(p, 0.05)
    assert sorted(rejected.tolist()) == [1, 3]


def test_mad_is_robust_to_outliers():
    x = np.r_[np.random.default_rng(0).normal(0, 1, 500), [1e6]]
    assert 0.5 < stats.mad(x) < 1.5


def test_empirical_tail_is_add_one_smoothed():
    ref = np.random.default_rng(0).normal(size=999)
    assert stats.empirical_tail(ref, 10.0, lower=False) == 1 / 1000
    assert stats.empirical_tail(ref, -10.0, lower=False) == 1.0
    assert stats.empirical_tail(ref, -10.0) == 1 / 1000
