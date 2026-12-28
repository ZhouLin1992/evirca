"""Fault-free reference statistics used to calibrate the perception agents."""
from __future__ import annotations

import collections

import numpy as np
import pandas as pd

from .telemetry import event_pairs, event_table

# Expected direction of a fault-induced change for the default metric set
# (+1 increase, -1 decrease, 0 two-sided) and the evidence type it produces.
DEFAULT_METRIC_TYPES = {
    "CpuUsageRate(%)": ("resource", +1),
    "MemoryUsageRate(%)": ("resource", +1),
    "PodServerLatencyP90(s)": ("latency", +1),
    "PodServerLatencyP99(s)": ("latency", +1),
    "PodClientLatencyP90(s)": ("latency", +1),
    "PodSuccessRate(%)": ("error", -1),
    "PodWorkload(Ops)": ("traffic", 0),
    "NetworkReceiveBytes": ("traffic", 0),
    "NetworkTransmitBytes": ("traffic", 0),
}


def window_stats(logs, spans, t_lo: float, t_hi: float) -> dict:
    """Statement counts, error counts and directly-follows counts of one fault-free window.

    Directly-follows counts are kept for three views: span-local sequences without and with child-span starts,
    and log-only sequences (used when traces are unavailable).
    """
    lg = logs[(logs.t >= t_lo) & (logs.t < t_hi)] if logs is not None else None
    sp = spans[(spans.start >= t_lo) & (spans.start < t_hi)] if spans is not None else None
    out = {"dur": float(t_hi - t_lo)}
    if lg is None or len(lg) == 0:
        return out
    out["svc_tot"] = collections.Counter(lg.svc.values)
    out["keys"] = collections.Counter(zip(lg.svc.values, lg.key.values))
    out["err"] = collections.Counter(lg.svc.values[lg.level.values != "INFO"])
    for child in (False, True):
        P = event_pairs(event_table(lg, sp if (sp is not None and len(sp)) else None, child))
        out[("ab", child)] = collections.Counter(zip(P.svc.values, P.a.values, P.b.values))
        out[("a", child)] = collections.Counter(zip(P.svc.values, P.a.values))
    P = event_pairs(event_table(lg, None, False))
    out[("ab_ns", False)] = collections.Counter(zip(P.svc.values, P.a.values, P.b.values))
    out[("a_ns", False)] = collections.Counter(zip(P.svc.values, P.a.values))
    return out


def build_corpus(windows) -> list:
    """Window statistics for an iterable of ``(logs, spans, t_lo, t_hi)`` fault-free windows."""
    return [window_stats(lg, sp, lo, hi) for lg, sp, lo, hi in windows]


def deviation_statistic(x, i: int, sign: int, npre: int = 3, npost: int = 3) -> float:
    """Largest signed deviation of the ``npost`` samples from ``i`` on from the median of the ``npre`` before."""
    pre = x[max(0, i - npre):i]
    post = x[i:i + npost]
    if len(pre) < 2 or len(post) < 1:
        return np.nan
    d = post - np.median(pre)
    return np.max(d * sign) if sign != 0 else np.max(np.abs(d))


def metric_null_distributions(metrics: dict, fault_times, metric_types: dict | None = None, margin: float = 240.0,
                              fault_duration: float = 180.0, npre: int = 3, npost: int = 3) -> dict:
    """Empirical null distributions of the metric deviation statistic.

    Args:
        metrics: ``service -> DataFrame`` with a ``timestamp`` column covering a long period (e.g. a day).
        fault_times: start times of known faults; anchors within ``margin`` seconds of a fault are excluded.
        metric_types: metric name -> (evidence type, direction); defaults to :data:`DEFAULT_METRIC_TYPES`.

    Returns:
        ``(service, metric) -> sorted array`` of deviation statistics at fault-free anchors.
    """
    metric_types = metric_types or DEFAULT_METRIC_TYPES
    tinj = np.asarray(list(fault_times), float)
    out = {}
    for svc, df in metrics.items():
        df = df.sort_values("timestamp")
        ts = df.timestamp.values.astype(float)
        ok = np.array([np.all((tinj > T + margin) | (tinj + fault_duration < T - margin)) for T in ts], dtype=bool)
        for m, (_, sign) in metric_types.items():
            if m not in df.columns:
                continue
            x = df[m].values.astype(float)
            vals = [deviation_statistic(x, i, sign, npre, npost) for i in np.where(ok)[0]]
            out[(svc, m)] = np.sort(np.array([v for v in vals if np.isfinite(v)]))
    return out


def concat_frames(frames):
    frames = [f for f in frames if f is not None and len(f)]
    return pd.concat(frames, ignore_index=True) if frames else None
