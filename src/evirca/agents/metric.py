"""Metric agent: deviations of pod metrics calibrated against empirical null distributions with FDR control."""
from __future__ import annotations

import numpy as np
from scipy import stats

from ..config import MetricAgentConfig
from ..evidence import Evidence
from ..stats import benjamini_hochberg, mad


class MetricAgent:
    name = "metric"

    def __init__(self, config: MetricAgentConfig | None = None):
        self.cfg = config or MetricAgentConfig()

    def run(self, ctx) -> list:
        cfg = self.cfg
        ev, tests = [], []
        if not ctx.metrics:
            return ev
        null_map = ctx.reference.metric_null or {}
        for svc, df in ctx.metrics.items():
            if len(df) == 0:
                continue
            ts = df.timestamp.values.astype(float)
            pre_i = np.where(ts < ctx.t0)[0][-cfg.n_pre:]
            post_i = np.where(ts > ctx.t0)[0][:cfg.n_post]
            if len(pre_i) < 2 or len(post_i) < 1:
                continue
            for m, (etype, sign) in cfg.metric_types.items():
                if m not in df.columns:
                    continue
                x = df[m].values.astype(float)
                if not (np.all(np.isfinite(x[pre_i])) and np.any(np.isfinite(x[post_i]))):
                    continue
                d = x[post_i] - np.median(x[pre_i])
                dd = np.nan_to_num(d * sign if sign != 0 else np.abs(d), nan=-np.inf)
                dobs = float(np.max(dd))
                if cfg.mode == "simple":
                    # uncalibrated robust z-score (ablation)
                    if not np.isfinite(dobs):
                        continue
                    sd = max(mad(x[pre_i]), 0.1 * abs(np.median(x[pre_i])), 1e-6)
                    z = dobs / sd
                    if z > cfg.z_simple:
                        T = ts[post_i][int(np.argmax(dd))] - ctx.t0
                        ev.append(Evidence(svc, "metric", etype, m, float(min(z, 30.0)), T - 60, T, 0.0,
                                           detail={"pre_median": float(np.median(x[pre_i])), "peak_dev": dobs}))
                    continue
                null = null_map.get((svc, m))
                if not np.isfinite(dobs) or null is None or len(null) < cfg.min_null:
                    continue
                loc = float(np.median(null))
                scale = max(mad(null), (np.quantile(null, 0.99) - loc) / 2.326, 1e-9)
                z = (dobs - loc) / scale
                T = ts[post_i][int(np.argmax(dd))] - ctx.t0
                tests.append((float(stats.norm.sf(z)), z, svc, m, etype, T, float(np.median(x[pre_i])), dobs))
        if not tests:
            return ev
        for i in benjamini_hochberg([t[0] for t in tests], cfg.fdr):
            p, z, svc, m, etype, T, med, dobs = tests[i]
            ev.append(Evidence(svc, "metric", etype, m, float(min(z, 30.0)), T - 60, T, p,
                               detail={"pre_median": med, "peak_dev": dobs}))
        return ev
