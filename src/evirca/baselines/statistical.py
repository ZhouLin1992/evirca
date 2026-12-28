"""Metric-based baselines: NSigma, BARO (robust scorer) and epsilon-Diagnosis; MM-BARO on all modalities."""
from __future__ import annotations

import numpy as np
from scipy import stats

from .features import finite_pair


def nsigma(F, G=None, entry=None) -> dict:
    sc = {}
    for (s, _), (a, b) in F["met"].items():
        a, b = finite_pair(a, b)
        if len(a) < 2 or len(b) < 1:
            continue
        z = np.max(np.abs(b - a.mean()) / (a.std() + 1e-9))
        sc[s] = max(sc.get(s, 0), min(z, 1e6))
    return sc


def baro(F, G=None, entry=None, use_series: bool = False) -> dict:
    """Robust scorer of BARO (median and inter-quartile range)."""
    sc = {}
    items = list(F["met"].items())
    if use_series:
        pre = F["bins_pre"]
        items += [((s, k), (v[pre], v[~pre])) for (s, k), v in F["ser"].items()]
    for (s, _), (a, b) in items:
        a, b = finite_pair(a, b)
        if len(a) < 2 or len(b) < 1:
            continue
        iqr = np.subtract(*np.percentile(a, [75, 25]))
        z = np.max(np.abs(b - np.median(a)) / (iqr + 1e-9))
        sc[s] = max(sc.get(s, 0), min(z, 1e6))
    return sc


def mm_baro(F, G=None, entry=None) -> dict:
    """Robust scorer applied to metrics, log volumes, error counts and trace latencies."""
    return baro(F, use_series=True)


def eps_diagnosis(F, G=None, entry=None) -> dict:
    """Energy distance between the standardised pre- and post-alarm samples."""
    sc = {}
    for (s, _), (a, b) in F["met"].items():
        a, b = finite_pair(a, b)
        if len(a) < 2 or len(b) < 1:
            continue
        sd = a.std() + 1e-9
        d = stats.energy_distance((a - a.mean()) / sd, (b - a.mean()) / sd)
        sc[s] = max(sc.get(s, 0), d)
    return sc
