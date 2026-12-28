"""Trace agent: server self time, request latency, request rate and edge gaps against a fault-free baseline."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from ..config import TraceAgentConfig
from ..data import BIN_WIDTH
from ..evidence import Evidence
from ..stats import mad, mann_whitney, onset_from_bins
from ..telemetry import edge_gaps, server_self


def standardise(df, val, keys, t0, min_pre=5, base=None, coarse=None):
    """Per-key log-ratio standardisation against baseline rows (``base`` mask, default: rows before ``t0``).
    Keys with fewer than ``min_pre`` baseline rows fall back to the ``coarse`` key.
    Returns the standardised values and ``key -> (baseline median, scale)``."""
    lv = np.log(df[val].values + 0.05)
    out = np.full(len(df), np.nan)
    pre = (df.start.values < t0) if base is None else base
    stats_ = {}
    for kk in ([keys] + ([coarse] if coarse else [])):
        for k, idx in df.groupby(kk, sort=False).indices.items():
            idx = idx[np.isnan(out[idx])]
            if len(idx) == 0:
                continue
            b = lv[idx][pre[idx]]
            if len(b) < min_pre:
                continue
            m, s_ = np.median(b), max(mad(b), 0.08)
            out[idx] = (lv[idx] - m) / s_
            stats_[k] = (math.exp(m) - 0.05, s_)
    return out, stats_


def series_evidence(ctx, svc, u, starts, etype, feature, min_effect, max_p, umax=10.0, peer="", base=None,
                    traces=None, witness_threshold=2.0, modality="trace"):
    """Evidence item for a standardised series whose post-alarm values exceed the baseline, or ``None``."""
    pre = (starts < ctx.t0) if base is None else base
    a, b = u[pre], u[(~pre) & (starts >= ctx.t0)]
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 5 or len(b) < 5:
        return None
    a, b = np.clip(a, -5, umax), np.clip(b, -5, umax)
    eff = float(np.mean(b) - np.mean(a))
    if eff < min_effect:
        return None
    p = stats.mannwhitneyu(b, a, alternative="greater").pvalue
    if p > max_p:
        return None
    inw = starts >= ctx.Ts
    bi = np.clip(((starts[inw] - ctx.Ts) // BIN_WIDTH).astype(int), 0, len(ctx.tb) - 1)
    vb = np.full(len(ctx.tb), np.nan)
    uu = np.clip(np.nan_to_num(u[inw], nan=0.0), -5, umax)
    s_ = pd.Series(uu).groupby(bi).mean()
    vb[s_.index.values] = s_.values
    vb = pd.Series(vb).ffill().fillna(0).values
    on = onset_from_bins(ctx.tb, vb, ctx.base_mask, 0.5 * eff, BIN_WIDTH)
    lo, hi = on if on else (0.0, ctx.Te - ctx.t0)
    det = {"pre_mean_u": float(np.mean(a)), "post_mean_u": float(np.mean(b)), "n_post": int(len(b))}
    if traces is not None:
        wm = (~pre) & (starts >= ctx.t0) & (np.nan_to_num(u) > witness_threshold)
        w = {}
        for tr_, t_ in zip(traces[wm], starts[wm]):
            if tr_ not in w or t_ < w[tr_]:
                w[tr_] = float(t_)
        det["witness"] = w
    return Evidence(svc, modality, etype, feature, min(eff * 2, 30.0), lo, hi, p, peer=peer, detail=det)


class TraceAgent:
    name = "trace"

    def __init__(self, config: TraceAgentConfig | None = None):
        self.cfg = config or TraceAgentConfig()

    def run(self, ctx) -> list:
        cfg = self.cfg
        ev = []
        sp = ctx.spans
        if sp is None:
            return ev
        t0 = ctx.t0
        srv = server_self(sp)
        gdf = edge_gaps(sp)
        ctx.srv, ctx.gdf = srv, gdf
        nsp = ctx.normal.get("spans") if ctx.normal is not None else None
        if nsp is not None and len(nsp):
            srv_n, gdf_n = server_self(nsp), edge_gaps(nsp)
        else:
            srv_n, gdf_n = srv.iloc[:0], gdf.iloc[:0]
        S = pd.concat([srv_n, srv], ignore_index=True)
        base_s = np.r_[np.ones(len(srv_n), bool), srv.start.values < t0]
        u_self, _ = standardise(S, "self", ["svc", "op"], t0, base=base_s)
        u_lat, _ = standardise(S, "dur", ["svc", "op"], t0, base=base_s)
        for svc, idx in S.groupby("svc").indices.items():
            if len(idx) <= 10:
                continue
            st_ = S.start.values[idx]
            trs = S.trace.values[idx]
            for u, etype, feat in ((u_self, "self", "request_self_time"), (u_lat, "latency", "request_latency")):
                e = series_evidence(ctx, svc, u[idx], st_, etype, feat, cfg.min_effect, cfg.max_p, cfg.u_max,
                                    base=base_s[idx], traces=trs, witness_threshold=cfg.witness_threshold)
                if e:
                    ev.append(e)
        for svc, idx in srv.groupby("svc").indices.items():
            c, pre, post = ctx.bin_counts(srv.start.values[idx])
            p = mann_whitney(c[post], c[pre], "two-sided")
            lr = math.log((c[post].mean() + 0.5) / (c[pre].mean() + 0.5)) if pre.any() and post.any() else 0.0
            if p < 0.01 and abs(lr) > math.log(1.5):
                ev.append(Evidence(svc, "trace", "traffic", "request_rate", min(abs(lr) * 4, 30), 0.0, ctx.Te - t0, p,
                                   detail={"log_rate_ratio": lr}))
        gd = pd.concat([gdf_n, gdf], ignore_index=True)
        if len(gd):
            base_g = np.r_[np.ones(len(gdf_n), bool), gdf.start.values < t0]
            u_gap, _ = standardise(gd, "gap", ["c", "s", "op"], t0, base=base_g, coarse=["c", "s"])
            groups = gd.groupby(["c", "s"]).indices
            ctx.tested_edges["trace"] = {k for k, v in groups.items() if len(v) > 10}
            for (c, s_), idx in groups.items():
                if len(idx) > 10:
                    e = series_evidence(ctx, s_, u_gap[idx], gd.start.values[idx], "net", "edge_network_gap",
                                        cfg.min_effect, cfg.max_p, cfg.u_max, peer=c, base=base_g[idx],
                                        traces=gd.trace.values[idx], witness_threshold=cfg.witness_threshold)
                    if e:
                        ev.append(e)
        return ev
