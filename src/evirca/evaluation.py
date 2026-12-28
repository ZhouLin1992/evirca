"""Evaluation metrics and paired significance tests."""
from __future__ import annotations

import numpy as np
from scipy import stats


def rank_of(ranking, root) -> int:
    return ranking.index(root) + 1 if root in ranking else 10 ** 6


def summarize(ranks) -> dict:
    """AC@1, AC@3, AC@5, Avg@5 and MRR of a list of root-cause ranks."""
    r = np.asarray(ranks)
    return {"AC@1": float(np.mean(r <= 1)), "AC@3": float(np.mean(r <= 3)), "AC@5": float(np.mean(r <= 5)),
            "Avg@5": float(np.mean([np.mean(r <= k) for k in range(1, 6)])), "MRR": float(np.mean(1.0 / r)),
            "n": int(len(r))}


def mcnemar_exact(correct_a, correct_b) -> tuple:
    """Exact McNemar test on paired binary outcomes. Returns ``(a_only, b_only, p)``."""
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    p = stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n01, n10, float(p)


def wilcoxon_reciprocal_rank(ranks_a, ranks_b) -> float:
    """Wilcoxon signed-rank test on the paired differences of reciprocal ranks (zero differences dropped)."""
    d = 1.0 / np.asarray(ranks_a, float) - 1.0 / np.asarray(ranks_b, float)
    d = d[d != 0]
    return float(stats.wilcoxon(d).pvalue) if len(d) else 1.0


def bootstrap_ci(values, n_boot: int = 5000, level: float = 0.95, seed: int = 0) -> tuple:
    """Percentile bootstrap interval of the mean."""
    rng = np.random.default_rng(seed)
    v = np.asarray(values, float)
    bs = [rng.choice(v, len(v)).mean() for _ in range(n_boot)]
    a = (1 - level) / 2
    return float(v.mean()), float(np.percentile(bs, 100 * a)), float(np.percentile(bs, 100 * (1 - a)))


def rank_with_ties(scores: dict, root, services, rng) -> int:
    """Rank of ``root`` when ``services`` are sorted by score; services without a score come last and ties are
    broken by ``rng``."""
    allsv = list(services)
    sc = {s: scores.get(s, -np.inf) for s in allsv}
    noise = {s: rng.random() * 1e-12 for s in allsv}
    order = sorted(allsv, key=lambda s: (-(sc[s] if np.isfinite(sc[s]) else -1e18), noise[s]))
    return order.index(root) + 1 if root in order else len(order)
