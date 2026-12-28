"""Verifier agent: request-level origin attribution and falsification tests on raw telemetry."""
from __future__ import annotations

import collections

import networkx as nx
import numpy as np
import pandas as pd

from ..config import VerifierConfig
from ..telemetry import edge_gaps, server_self
from .trace import standardise


def request_origin_votes(ev, graph, types=("transition",), tol: float = 0.0):
    """Attribute every anomalous request to its origin service.

    In each request (trace) that witnesses an anomaly of the given types, the candidate origins are the anomalous
    services without an anomalous descendant in the same request; among them, the services whose first anomaly
    occurs within ``tol`` seconds of the earliest are retained. Returns fractional votes per service and, for each
    voted service, one witness request with its anomalous services in time order.
    """
    anomalies = collections.defaultdict(dict)
    for e in ev:
        if e.etype not in types:
            continue
        for tr, t in e.witnesses.items():
            if e.svc not in anomalies[tr] or t < anomalies[tr][e.svc]:
                anomalies[tr][e.svc] = t
    desc = {}
    votes, paths = collections.Counter(), {}
    for tr, d in anomalies.items():
        svcs = list(d)
        for s in svcs:
            if s not in desc:
                desc[s] = nx.descendants(graph, s) if s in graph else set()
        orig = [s for s in svcs if not any((o != s and o in desc[s]) for o in svcs)]
        if len(orig) > 1:
            tmin = min(d[s] for s in orig)
            orig = [s for s in orig if d[s] <= tmin + tol]
        for s in orig:
            votes[s] += 1.0 / len(orig)
            if s not in paths:
                paths[s] = (tr, sorted(d.items(), key=lambda kv: kv[1]))
    return votes, paths


class VerifierState:
    """Request-level facts extracted once per incident and used by the verification tests."""

    def __init__(self, aff=None, lat_excess=None, attr=None, sym=None, all_post=None):
        self.aff = aff or {}
        self.lat_excess = lat_excess or {}
        self.attr = attr or {}
        self.sym = sym or set()
        self.all_post = all_post or set()

    def as_dict(self):
        return {"aff": self.aff, "lat_excess": self.lat_excess, "attr": self.attr, "sym": self.sym,
                "all_post": self.all_post}


class VerifierAgent:
    name = "verifier"

    def __init__(self, config: VerifierConfig | None = None):
        self.cfg = config or VerifierConfig()

    def prepare(self, ctx) -> VerifierState:
        """Collect symptomatic requests, per-service anomalous requests and latency attributions."""
        uthr = self.cfg.u_threshold
        t0 = ctx.t0
        st = VerifierState()
        G = ctx.G
        if ctx.logs is not None:
            lg = ctx.logs[ctx.logs.t >= t0]
            st.all_post |= set(lg.trace.values)
            le = lg[lg.level != "INFO"]
            # error origin per request: erroring services without erroring descendants
            for tr, svcs in le.groupby("trace").svc.agg(lambda x: set(x)).items():
                st.sym.add(tr)
                for s in svcs:
                    desc = nx.descendants(G, s) if s in G else set()
                    if not (desc & svcs):
                        st.aff.setdefault(s, set()).add(tr)
        if ctx.spans is not None:
            srv = ctx.srv if ctx.srv is not None else server_self(ctx.spans)
            gdf = ctx.gdf if ctx.gdf is not None else edge_gaps(ctx.spans)
            st.all_post |= set(srv.trace[srv.start >= t0].values)
            root = srv[srv.psvc == "ROOT"]
            u_root, stats_root = standardise(root, "dur", ["op"], t0)
            slow = (root.start.values >= t0) & (np.nan_to_num(u_root) > uthr)
            med = np.array([stats_root.get(o, (np.nan,))[0] for o in root.op.values])
            exc = root.dur.values - med
            for tr, x in zip(root.trace.values[slow], exc[slow]):
                if np.isfinite(x) and x > 0:
                    st.lat_excess[tr] = x
            st.sym |= set(st.lat_excess)
            u_self, stats_self = standardise(srv, "self", ["svc", "op"], t0)
            m = (srv.start.values >= t0) & (np.nan_to_num(u_self) > uthr)
            for s, tr in zip(srv.svc.values[m], srv.trace.values[m]):
                st.aff.setdefault(s, set()).add(tr)
            stats_gap = {}
            if len(gdf):
                u_gap, stats_gap = standardise(gdf, "gap", ["c", "s", "op"], t0)
                m = (gdf.start.values >= t0) & (np.nan_to_num(u_gap) > uthr)
                for c, s, tr in zip(gdf.c.values[m], gdf.s.values[m], gdf.trace.values[m]):
                    st.aff.setdefault(s, set()).add(tr)
                    st.aff.setdefault(c, set()).add(tr)
            # counterfactual attribution: excess self time and gap time relative to the baseline medians
            keep = set(st.lat_excess)
            om = srv.trace.isin(keep).values
            medo = np.array([stats_self.get(k, (np.nan,))[0] for k in zip(srv.svc.values[om], srv.op.values[om])])
            parts = [pd.DataFrame({"svc": srv.svc.values[om], "trace": srv.trace.values[om],
                                   "x": np.clip(srv.self.values[om] - medo, 0, None)})]
            if len(gdf):
                gm = gdf.trace.isin(keep).values
                medg = np.array([stats_gap.get(k, (np.nan,))[0]
                                 for k in zip(gdf.c.values[gm], gdf.s.values[gm], gdf.op.values[gm])])
                xg = np.clip(gdf.gap.values[gm] - medg, 0, None)
                parts.append(pd.DataFrame({"svc": gdf.s.values[gm], "trace": gdf.trace.values[gm], "x": xg}))
                parts.append(pd.DataFrame({"svc": gdf.c.values[gm], "trace": gdf.trace.values[gm], "x": xg}))
            att = pd.concat(parts).dropna().groupby(["svc", "trace"]).x.sum()
            for (s, tr), x in att.items():
                st.attr.setdefault(s, {})[tr] = x
        return st

    @staticmethod
    def tests(state: VerifierState, s, hyp) -> dict:
        """Temporal precedence, cross-modal corroboration, trace-linked co-occurrence and counterfactual
        latency attribution for hypothesis ``s``."""
        res = {"temporal": float(hyp["temporal_ok"]), "corroboration": hyp["local_modalities"] / 3.0}
        if state.sym and state.all_post:
            aff = state.aff.get(s, set()) & state.all_post
            ref = state.all_post - state.sym
            p_sym = len(aff & state.sym) / max(len(state.sym), 1)
            p_ref = len(aff & ref) / max(len(ref), 1)
            lift = (p_sym + 1e-3) / (p_ref + 1e-3)
            res["cooccur"] = float(p_sym * max(0.0, 1 - 1 / lift))
        if state.lat_excess:
            a = state.attr.get(s, {})
            tot = sum(state.lat_excess.values())
            res["counterfactual"] = float(sum(min(a.get(t, 0.0), x) for t, x in state.lat_excess.items()) / tot)
        return res
