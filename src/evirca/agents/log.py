"""Log agent: error bursts, statement shares, broken code-path transitions and log-derived inter-service timing,
each calibrated against fault-free reference windows."""
from __future__ import annotations

import collections
import math

import numpy as np
import pandas as pd
from scipy import stats

from ..config import LogAgentConfig
from ..data import BIN_WIDTH
from ..evidence import Evidence
from ..stats import dispersion, empirical_tail, first_times, mann_whitney, onset_from_bins
from ..telemetry import event_pairs, event_table
from .trace import series_evidence, standardise


class LogAgent:
    name = "log"

    def __init__(self, config: LogAgentConfig | None = None):
        self.cfg = config or LogAgentConfig()

    def run(self, ctx) -> list:
        cfg = self.cfg
        ev = []
        lg = ctx.logs
        if lg is None:
            return ev
        t0 = ctx.t0
        nl = ctx.normal["logs"] if (ctx.normal is not None and ctx.normal.get("logs") is not None) else None
        corpus = ctx.corpus if cfg.use_corpus else None
        t_pre, t_post = max(t0 - ctx.Ts, 1.0), max(ctx.Te - t0, 1.0)
        for svc, idx in lg.groupby("svc").indices.items():
            g = lg.iloc[idx]
            tt = g.t.values
            post = tt >= t0
            tot, preb, postb = ctx.bin_counts(tt)
            n_pre, n_post = int((~post).sum()), int(post.sum())
            # error and warning bursts (quasi-Poisson rate test)
            err = g.level.values != "INFO"
            e_pre, e_post = int((err & ~post).sum()), int((err & post).sum())
            if e_post >= 3:
                c, _, _ = ctx.bin_counts(tt[err])
                phi = dispersion(c[preb]) if preb.sum() >= 3 else 1.0
                lam = (e_pre + 0.5) / t_pre
                z = (e_post - lam * t_post) / math.sqrt(phi * lam * t_post)
                ratio = (e_post / t_post) / lam
                ph = 0.0
                if corpus:
                    rates = [w.get("err", {}).get(svc, 0) / w["dur"] for w in corpus if w["dur"] > 20]
                    ph = empirical_tail(rates, (e_post / t_post) / 1.25, lower=False)
                if z > cfg.z and ratio > 2 and ph <= cfg.p_hist:
                    on = self._onset(ctx, tt[err])
                    top = g[err & post].key.value_counts().index[0]
                    ev.append(Evidence(svc, "log", "error", "error_log_rate", min(math.log(ratio) * 3, 30),
                                       on[0], on[1], float(stats.norm.sf(z)),
                                       detail={"pre": e_pre, "post": e_post, "top_key": top,
                                               "witness": first_times(g.trace.values[err & post], tt[err & post])}))
            # log volume (bin-level test; request mixes are bursty)
            if preb.any() and postb.any():
                p = mann_whitney(tot[postb], tot[preb], "two-sided")
                lr = math.log((tot[postb].mean() + 0.5) / (tot[preb].mean() + 0.5))
                if p < 0.01 and abs(lr) > math.log(1.5):
                    ev.append(Evidence(svc, "log", "traffic", "log_volume", min(abs(lr) * 4, 30), 0.0, ctx.Te - t0, p,
                                       detail={"log_rate_ratio": lr}))
            # statement shares relative to the service's own volume (quasi-binomial)
            if n_post < 5:
                continue
            gn = nl[nl.svc == svc] if nl is not None else None
            n_norm = 0 if gn is None else len(gn)
            kc_pre = g.key[~post].value_counts()
            kc_post = g.key[post].value_counts()
            kc_n = gn.key.value_counts() if n_norm else pd.Series(dtype=float)
            for key in set(kc_pre.index) | set(kc_post.index):
                a_, b_, n_ = int(kc_pre.get(key, 0)), int(kc_post.get(key, 0)), int(kc_n.get(key, 0))
                if a_ + b_ + n_ < cfg.min_count:
                    continue
                base_n, base_N = a_ + n_, n_pre + n_norm
                if base_N < 10:
                    continue
                share = (base_n + 0.5) / (base_N + 1)
                exp_b = share * n_post
                km = g.key.values == key
                c, _, _ = ctx.bin_counts(tt[km])
                phi = dispersion(c[preb], tot[preb]) if preb.sum() >= 3 else 1.0
                z = (b_ - exp_b) / math.sqrt(phi * n_post * share * (1 - share) + 1e-9)
                ph_lo = ph_hi = 0.0
                if corpus:
                    sh = [w["keys"].get((svc, key), 0) / w["svc_tot"][svc] for w in corpus
                          if "svc_tot" in w and w["svc_tot"].get(svc, 0) >= 10]
                    sp_ = b_ / n_post
                    ph_lo = empirical_tail(sh, sp_ * 1.25 + 0.01, lower=True)
                    ph_hi = empirical_tail(sh, sp_ / 1.25, lower=False)
                if z < -cfg.z and b_ < 0.4 * exp_b and base_n >= 5 and ph_lo <= cfg.p_hist:
                    on = self._onset_share(ctx, tt, km, share)
                    ev.append(Evidence(svc, "log", "missing", key, min(-math.log((b_ + 0.5) / exp_b) * 3, 30),
                                       on[0], on[1], float(stats.norm.cdf(z)),
                                       detail={"base": base_n, "post": b_, "expected": exp_b}))
                elif z > cfg.z and b_ > 2.5 * exp_b and b_ >= 5 and ph_hi <= cfg.p_hist:
                    lv = g.level.values[km][0]
                    on = self._onset(ctx, tt[km])
                    ev.append(Evidence(svc, "log", "error" if lv != "INFO" else "flow", key,
                                       min(math.log((b_ + 0.5) / (exp_b + 0.5)) * 3, 30), on[0], on[1],
                                       float(stats.norm.sf(z)),
                                       detail={"base": base_n, "post": b_, "expected": exp_b,
                                               "witness": first_times(g.trace.values[km & post], tt[km & post])}))
        ev += self.transitions(ctx)
        ev += self.log_gaps(ctx)
        return ev

    # ------------------------------------------------------------------ log-derived inter-service timing
    @staticmethod
    def _gap_table(lg, G):
        lg = lg.sort_values(["trace", "t"], kind="mergesort")
        tr, sv, kk, tt = lg.trace.values, lg.svc.values, lg.key.values, lg.t.values
        m = (tr[1:] == tr[:-1]) & (sv[1:] != sv[:-1])
        u, v = sv[:-1][m], sv[1:][m]
        adj = np.array([G.has_edge(a, b) or G.has_edge(b, a) for a, b in zip(u, v)], dtype=bool)
        df = pd.DataFrame({"u": u, "v": v, "k1": kk[:-1][m], "k2": kk[1:][m], "start": tt[1:][m],
                           "gap": (tt[1:][m] - tt[:-1][m]) * 1e3, "trace": tr[1:][m]})
        return df[adj] if len(df) else df

    def log_gaps(self, ctx) -> list:
        """Inter-service gaps between consecutive log lines of the same request emitted by adjacent services."""
        cfg = self.cfg
        ev = []
        df = self._gap_table(ctx.logs, ctx.G)
        nl = ctx.normal.get("logs") if ctx.normal is not None else None
        dn = self._gap_table(nl, ctx.G) if nl is not None else df.iloc[:0]
        D = pd.concat([dn, df], ignore_index=True)
        if len(df) < 10:
            return ev
        base = np.r_[np.ones(len(dn), bool), df.start.values < ctx.t0]
        ug, _ = standardise(D, "gap", ["u", "v", "k1", "k2"], ctx.t0, base=base, coarse=["u", "v"])
        D["e1"] = np.minimum(D.u.values, D.v.values)
        D["e2"] = np.maximum(D.u.values, D.v.values)
        groups = D.groupby(["e1", "e2"]).indices
        ctx.tested_edges["log"] = {k for k, v in groups.items() if len(v) > 10}
        for (a_, b_), idx in groups.items():
            if len(idx) <= 10:
                continue
            e = series_evidence(ctx, b_, ug[idx], D.start.values[idx], "net", "log_derived_gap", cfg.gap_min_effect,
                                cfg.gap_max_p, peer=a_, base=base[idx], traces=D.trace.values[idx], modality="log")
            if e:
                ev.append(e)
        return ev

    def _onset(self, ctx, times):
        c = np.histogram(times, bins=ctx.edges_bins)[0].astype(float)
        on = onset_from_bins(ctx.tb, c, ctx.base_mask, 1.0, BIN_WIDTH)
        return on if on else (0.0, ctx.Te - ctx.t0)

    @staticmethod
    def _onset_share(ctx, tt, km, share):
        """First 10 s bin after the alarm whose statement share falls below half of the baseline share."""
        edges = np.arange(ctx.Ts, ctx.Te + 1e-9, 10.0)
        tot = np.histogram(tt, bins=edges)[0]
        k = np.histogram(tt[km], bins=edges)[0]
        for i in range(len(tot)):
            if edges[i + 1] > ctx.t0 and tot[i] >= 2 and k[i] / tot[i] < 0.5 * share:
                return edges[i] - ctx.t0, edges[i + 1] - ctx.t0
        return 0.0, ctx.Te - ctx.t0

    # ------------------------------------------------------------------ code-path transitions
    def transitions(self, ctx) -> list:
        """Broken directly-follows transitions. Span-local sequences are used only when traces cover at least
        ``min_trace_coverage`` of the logged requests, so that the view matches the reference statistics."""
        if ctx.logs is None:
            return []
        spans = ctx.spans
        if spans is not None:
            lt = set(ctx.logs.trace.values)
            st = set(spans.trace.values)
            if len(lt) and len(lt & st) / len(lt) < self.cfg.min_trace_coverage:
                spans = None
        ev, seen = [], set()
        for child in (False, True):
            if child and spans is None:
                continue
            for e in self._transitions(ctx, spans, child):
                k = (e.svc, e.feature)
                e.detail["view"] = "child" if child else "plain"
                if k not in seen:
                    seen.add(k)
                    ev.append(e)
        return ev

    def _transitions(self, ctx, spans, child):
        cfg = self.cfg
        ev = []
        t0 = ctx.t0
        P = event_pairs(event_table(ctx.logs, spans, child))
        A = P[P.t >= t0]
        kab, ka = (("ab", child), ("a", child)) if spans is not None else (("ab_ns", False), ("a_ns", False))
        wins = [w for w in (ctx.corpus or []) if kab in w] if cfg.use_corpus else []
        if wins:
            ca, cab = collections.Counter(), collections.Counter()
            for w in wins:
                ca.update(w[ka])
                cab.update(w[kab])
            na = pd.Series(dict(ca))
            nab = pd.Series(dict(cab))
            if len(na):
                na.index = pd.MultiIndex.from_tuples(na.index)
                nab.index = pd.MultiIndex.from_tuples(nab.index)
        else:
            normal = [P[P.t < t0]]
            if ctx.normal is not None and ctx.normal.get("logs") is not None:
                en = event_table(ctx.normal["logs"], ctx.normal.get("spans") if spans is not None else None, child)
                normal.append(event_pairs(en))
            N = pd.concat(normal, ignore_index=True)
            na = N.groupby(["svc", "a"]).size()
            nab = N.groupby(["svc", "a", "b"]).size()
        if len(na) == 0 or len(A) == 0:
            return ev
        aa = A.groupby(["svc", "a"]).size()
        aab = A.groupby(["svc", "a", "b"]).size()
        broken = {}
        for (svc, a, b), cnt in nab.items():
            n_a = na[(svc, a)]
            if n_a < 5:
                continue
            q = (cnt + 0.5) / (n_a + 1)
            if q < 0.3:
                continue
            m_a = aa.get((svc, a), 0)
            if m_a < 3:
                continue
            m_ab = aab.get((svc, a, b), 0)
            if m_ab < 0.5 * q * m_a:
                p = stats.binom.cdf(m_ab, m_a, q)
                ph = 0.0
                if wins:
                    pis = [w[kab].get((svc, a, b), 0) / w[ka][(svc, a)] for w in wins if w[ka].get((svc, a), 0) >= 3]
                    ph = empirical_tail(pis, m_ab / m_a + 0.1, lower=True)
                if p < cfg.p_transition and ph <= cfg.p_hist:
                    st = min(-math.log((m_ab + 0.5) / (q * m_a)) * 3, 30) * (1 - ph)
                    # interval-censored onset: last normal a -> b before the first broken occurrence of a
                    xa = P[(P.svc == svc) & (P.a == a)]
                    bad = xa[(xa.t >= t0) & (xa.b != b)].t.values
                    hi = (bad.min() - t0) if len(bad) else 0.0
                    good = xa[(xa.b == b) & (xa.t < t0 + hi)].t.values
                    lo = (good.max() - t0) if len(good) else (ctx.Ts - t0)
                    xb = xa[(xa.t >= t0) & (xa.b != b)]
                    e = Evidence(svc, "log", "transition", f"{a} -> {b}", st, min(lo, hi), hi + BIN_WIDTH, p,
                                 detail={"a": a, "b": b, "p_normal": float(q), "post_a": int(m_a), "post_ab": int(m_ab),
                                         "witness": first_times(xb.trace.values, xb.t.values), "p_hist": float(ph)})
                    ev.append(e)
                    broken.setdefault((svc, a), []).append(e)
        for (svc, a, b), cnt in aab.items():
            if (svc, a, b) in nab.index or cnt < 3 or (svc, a) not in broken:
                continue
            if cnt / aa[(svc, a)] >= 0.3:
                for e in broken[(svc, a)]:
                    e.detail.setdefault("new_successors", []).append(b)
                    e.strength = min(e.strength + 1.0, 30)
        return ev
