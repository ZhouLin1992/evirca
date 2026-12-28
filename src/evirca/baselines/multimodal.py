"""PDiagnose: votes over metric, log and trace anomalies."""
from __future__ import annotations

import numpy as np

from .features import finite_pair


def pdiagnose(F, G=None, entry=None) -> dict:
    pre = F["bins_pre"]
    sc = {}
    for s in F["services"]:
        v = 0.0
        mz = max([np.max(np.abs((b - np.median(a)) / (1.4826 * np.median(np.abs(a - np.median(a))) + 1e-6)))
                  for (ss, _), (a, b) in F["met"].items() if ss == s and len(a) >= 2 and len(b) >= 1
                  and np.all(np.isfinite(a)) and np.all(np.isfinite(b))] or [0])
        v += mz > 3
        e = F["ser"].get((s, "err"))
        if e is not None and pre.any() and (~pre).any():
            v += e[~pre].mean() > 2 * e[pre].mean() + 0.1
        lat = F["ser"].get((s, "lat"))
        if lat is not None:
            a, b = finite_pair(lat[pre], lat[~pre])
            if len(a) >= 2 and len(b) >= 1:
                v += np.max(b) > np.median(a) + 3 * (1.4826 * np.median(np.abs(a - np.median(a))) + 1e-6)
        sc[s] = v + 1e-3 * min(mz, 100) / 100
    return sc
