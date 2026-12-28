"""Statistical helpers shared by the agents."""
from __future__ import annotations

import numpy as np
from scipy import stats


def mad(x) -> float:
    """Scaled median absolute deviation (consistent with the standard deviation under normality)."""
    x = np.asarray(x, float)
    return 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) else 0.0


def onset_from_bins(tb, vb, base_mask, thr_abs, bin_width, min_run=2):
    """First post-baseline bin whose value exceeds the baseline by ``max(3 sd, thr_abs)`` and stays elevated
    in at least ``min_run`` of the following three bins. Returns ``(lo, hi)`` or ``None``."""
    vb = np.asarray(vb, float)
    if base_mask.sum() >= 3:
        mu, sd = np.nanmean(vb[base_mask]), np.nanstd(vb[base_mask])
    else:
        mu, sd = 0.0, 0.0
    thr = mu + max(3 * sd, thr_abs)
    idx = np.where(~base_mask)[0]
    for k, i in enumerate(idx):
        run = vb[idx[k:k + 3]]
        if np.isfinite(vb[i]) and vb[i] > thr and np.sum(run > thr) >= min(min_run, len(run)):
            return tb[i], tb[i] + bin_width
    return None


def empirical_tail(values, x, lower=True) -> float:
    """Add-one smoothed empirical tail probability of ``x`` among reference values."""
    v = np.asarray(values, float)
    if len(v) == 0:
        return 1.0
    k = np.sum(v <= x) if lower else np.sum(v >= x)
    return (1.0 + k) / (1.0 + len(v))


def dispersion(counts, totals=None) -> float:
    """Quasi-Poisson (``totals is None``) or quasi-binomial dispersion estimated from bins, bounded to [1, 10]."""
    counts = np.asarray(counts, float)
    if totals is None:
        mu = counts.mean()
        if len(counts) < 3 or mu <= 0:
            return 1.0
        return float(np.clip(counts.var(ddof=1) / mu, 1.0, 10.0))
    totals = np.asarray(totals, float)
    k = totals > 0
    if k.sum() < 3:
        return 1.0
    p = counts[k].sum() / totals[k].sum()
    if p <= 0 or p >= 1:
        return 1.0
    chi = np.sum((counts[k] - totals[k] * p) ** 2 / (totals[k] * p * (1 - p))) / (k.sum() - 1)
    return float(np.clip(chi, 1.0, 10.0))


def mann_whitney(post, pre, alternative) -> float:
    if len(post) < 2 or len(pre) < 2:
        return 1.0
    try:
        return float(stats.mannwhitneyu(post, pre, alternative=alternative).pvalue)
    except ValueError:
        return 1.0


def benjamini_hochberg(pvalues, q) -> np.ndarray:
    """Indices (sorted by p-value) of the hypotheses rejected by the Benjamini-Hochberg procedure."""
    ps = np.asarray(pvalues, float)
    order = np.argsort(ps)
    m = len(ps)
    k_max = 0
    for rank, i in enumerate(order, 1):
        if ps[i] <= q * rank / m:
            k_max = rank
    return order[:k_max]


def first_times(traces, times) -> dict:
    """Earliest time per trace id."""
    w = {}
    for tr, t in zip(traces, times):
        if tr not in w or t < w[tr]:
            w[tr] = float(t)
    return w
