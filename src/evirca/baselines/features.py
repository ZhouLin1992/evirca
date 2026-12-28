"""Shared inputs of the baselines: pre/post metric samples, 10 s service series and request sets."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..agents.trace import standardise
from ..telemetry import server_self

BASELINE_METRICS = ("CpuUsageRate(%)", "MemoryUsageRate(%)", "SyscallRead", "SyscallWrite", "NetworkReceiveBytes",
                    "NetworkTransmitBytes", "PodClientLatencyP90(s)", "PodServerLatencyP90(s)",
                    "PodClientLatencyP99(s)", "PodServerLatencyP99(s)", "PodWorkload(Ops)", "PodSuccessRate(%)")


def baseline_features(ctx, metrics=BASELINE_METRICS, bin_width: float = 10.0, pre_window: float = 300.0,
                      post_window: float = 180.0) -> dict:
    """Feature dictionary consumed by all baselines.

    ``met``: (service, metric) -> (pre samples, post samples) of the one-minute metrics;
    ``ser``: (service, kind) -> binned series (latency p90, self time, requests, log volume, error logs);
    ``traces``: anomalous, post-alarm and pre-alarm entry requests and the services each request visits;
    ``edge_abn``: standardised latency of every caller -> callee call.
    """
    t0 = ctx.t0
    F = {"services": ctx.services, "met": {}, "ser": {}, "traces": None}
    for s, df in (ctx.metrics or {}).items():
        ts = df.timestamp.values.astype(float)
        pre = (ts < t0) & (ts >= t0 - pre_window)
        post = (ts > t0) & (ts <= t0 + post_window)
        for m in metrics:
            if m in df.columns:
                x = df[m].values.astype(float)
                F["met"][(s, m)] = (x[pre], x[post])
    edges = np.arange(ctx.Ts, ctx.Te + 1e-9, bin_width)
    if len(edges) < 4:
        edges = np.linspace(ctx.Ts, ctx.Te, 5)
    F["bins_pre"] = edges[1:] <= t0
    nb = len(edges) - 1

    def binned(times, vals=None, agg="count"):
        bi = np.clip(np.searchsorted(edges, times, side="right") - 1, 0, nb - 1)
        out = np.full(nb, np.nan if agg != "count" else 0.0)
        if len(times) == 0:
            return out
        if agg == "count":
            return np.bincount(bi, minlength=nb).astype(float)
        g = pd.Series(vals).groupby(bi)
        r = g.quantile(0.9) if agg == "p90" else g.mean()
        out[r.index.values] = r.values
        return out

    if ctx.spans is not None:
        srv = server_self(ctx.spans)
        u, _ = standardise(srv, "dur", ["svc", "op"], t0)
        srv = srv.assign(u=u)
        for s, g in srv.groupby("svc"):
            F["ser"][(s, "lat")] = binned(g.start.values, g.dur.values, "p90")
            F["ser"][(s, "self")] = binned(g.start.values, g["self"].values, "mean")
            F["ser"][(s, "req")] = binned(g.start.values)
        root = srv[srv.psvc == "ROOT"]
        abn = set(root.trace[(root.start >= t0) & (np.nan_to_num(root.u) > 3)])
        post_tr = set(root.trace[root.start >= t0])
        pre_tr = set(root.trace[root.start < t0])
        tr_svcs = srv.groupby("trace").svc.agg(lambda x: set(x))
        F["traces"] = {"abn": abn, "post": post_tr, "pre": pre_tr, "svcs": tr_svcs.to_dict()}
        sv = srv[srv.psvc != "ROOT"]
        ue, _ = standardise(sv, "dur", ["psvc", "svc", "op"], t0)
        F["edge_abn"] = sv.assign(u=ue)[["trace", "psvc", "svc", "start", "u"]]
    if ctx.logs is not None:
        for s, g in ctx.logs.groupby("svc"):
            F["ser"][(s, "log")] = binned(g.t.values)
            F["ser"][(s, "err")] = binned(g.t.values[g.level.values != "INFO"])
    return F


def finite_pair(x_pre, x_post):
    return x_pre[np.isfinite(x_pre)], x_post[np.isfinite(x_post)]


def latency_series(F, s):
    v = F["ser"].get((s, "lat"))
    if v is None:
        return None
    v = pd.Series(v).interpolate(limit_direction="both").values
    return v if np.all(np.isfinite(v)) else None


def anomaly_score(F, s) -> float:
    """Largest robust z-score of a service over its metrics and binned series."""
    z = 0.0
    pre = F["bins_pre"]
    cand = [(a, b) for (ss, _), (a, b) in F["met"].items() if ss == s]
    cand += [(v[pre], v[~pre]) for (ss, _), v in F["ser"].items() if ss == s]
    for a, b in cand:
        a, b = finite_pair(a, b)
        if len(a) < 2 or len(b) < 1:
            continue
        sd = 1.4826 * np.median(np.abs(a - np.median(a))) + 1e-6 * (abs(np.median(a)) + 1)
        z = max(z, min(np.max(np.abs(b - np.median(a))) / sd, 1e3))
    return z
