"""Trace-based baselines: MicroRank and TraceRCA."""
from __future__ import annotations

import numpy as np


def microrank(F, G=None, entry=None) -> dict:
    """Spectrum-based localisation (DStar, exponent 2) with request weights inversely proportional to coverage."""
    T = F["traces"]
    if T is None or not T["abn"]:
        return {}
    post, abn = T["post"], T["abn"]
    nor = post - abn
    svcs = T["svcs"]
    w = {t: 1.0 / max(len(svcs.get(t, ())), 1) for t in post}
    allsv = set().union(*[svcs[t] for t in post if t in svcs])
    sc = {}
    for s in allsv:
        ef = sum(w[t] for t in abn if s in svcs.get(t, ()))
        nf = sum(w[t] for t in abn) - ef
        ep = sum(w[t] for t in nor if s in svcs.get(t, ()))
        sc[s] = ef ** 2 / (ep + nf + 1e-9)
    return sc


def tracerca(F, G=None, entry=None) -> dict:
    """Support and confidence of services in requests with anomalous invocations."""
    E = F.get("edge_abn")
    if E is None or len(E) == 0:
        return {}
    ab = E[np.nan_to_num(E.u.values) > 3]
    abn_tr = set(ab.trace)
    if not abn_tr:
        return {}
    sc = {}
    for s, g in E.groupby("svc"):
        tr = set(g.trace)
        a = len(tr & abn_tr)
        sc[s] = (a / len(abn_tr)) * (a / max(len(tr), 1))
    own = ab.groupby("svc").size()
    for s in sc:
        sc[s] += 1e-3 * own.get(s, 0) / max(len(ab), 1)
    return sc
