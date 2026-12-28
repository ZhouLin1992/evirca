import numpy as np

from evirca.evaluation import mcnemar_exact, rank_with_ties, summarize


def test_summarize():
    s = summarize([1, 2, 1, 6])
    assert s["AC@1"] == 0.5 and s["AC@3"] == 0.75 and s["AC@5"] == 0.75
    assert abs(s["MRR"] - (1 + 0.5 + 1 + 1 / 6) / 4) < 1e-12


def test_mcnemar_symmetry():
    a = np.array([1, 1, 0, 0, 1], bool)
    b = np.array([1, 0, 1, 0, 0], bool)
    n01, n10, p = mcnemar_exact(a, b)
    assert (n01, n10) == (2, 1) and 0 < p <= 1


def test_unscored_services_rank_last():
    rng = np.random.default_rng(0)
    assert rank_with_ties({"a": 2.0, "b": 1.0}, "b", ["a", "b", "c"], rng) == 2
    assert rank_with_ties({"a": 2.0}, "c", ["a", "b", "c"], rng) in (2, 3)
