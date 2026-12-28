"""Hypothesis agent: typed temporal propagation scoring of single-root hypotheses on the dependency graph."""
from __future__ import annotations

import math

import networkx as nx
import numpy as np

from ..config import HypothesisConfig
from ..evidence import LOCAL_ONLY_TYPES, LOCAL_PROB, ORIGIN_TYPES, PROPAGATION_PROB, UPSTREAM_TYPES


class HypothesisAgent:
    name = "hypothesis"

    def __init__(self, config: HypothesisConfig | None = None):
        self.cfg = config or HypothesisConfig()

    def _prepare(self, graph, services):
        nodes = list(set(graph.nodes()) | set(services))
        self.dist = {s: (nx.single_source_shortest_path_length(graph, s) if s in graph else {s: 0}) for s in nodes}
        self.nodes = nodes

    def explain(self, e, s, onset_root):
        """Probability that evidence ``e`` arises when ``s`` is the root cause, its hop distance and whether the
        explanation is temporally admissible."""
        cfg = self.cfg
        t = e.etype
        if e.svc == s or e.peer == s:
            return LOCAL_PROB[t], 0, True
        if t in LOCAL_ONLY_TYPES:
            return cfg.eps0, None, True
        if not cfg.typed:
            d = self.dist.get(e.svc, {}).get(s)
            if d is None:
                d = self.dist.get(s, {}).get(e.svc)
        elif t in UPSTREAM_TYPES:
            d = self.dist.get(e.svc, {}).get(s)           # the caller e.svc reaches the callee s
        else:                                             # traffic: either direction, weak
            d = self.dist.get(s, {}).get(e.svc)
            if d is None:
                d = self.dist.get(e.svc, {}).get(s)
        if d is None:
            return cfg.eps0, None, True
        p = PROPAGATION_PROB.get(t, 0.8) * cfg.gamma ** (d - 1)
        ok = True
        if cfg.temporal and onset_root is not None:
            lo_r, hi_r = onset_root
            ok = (e.hi + cfg.tol >= lo_r) and (e.lo - hi_r <= cfg.H)
            if not ok:
                p *= cfg.kappa
        return max(p, cfg.eps0), d, ok

    def _consistency(self, tested_edges, ev, s, modality):
        key = (s, modality)
        if key not in self._cons:
            tested = tested_edges.get(modality, set())
            inc = {tuple(sorted(x)) for x in tested if s in x}
            bad = {tuple(sorted((e.svc, e.peer))) for e in ev
                   if e.etype == "net" and e.modality == modality and s in (e.svc, e.peer)}
            self._cons[key] = (len(bad) / len(inc | bad)) if (inc | bad) else 1.0
        return self._cons[key]

    def score(self, ev, graph, services, tested_edges=None) -> dict:
        """Score every candidate service; returns ``service -> hypothesis record``."""
        cfg = self.cfg
        tested_edges = tested_edges or {}
        self._prepare(graph, services)
        self._cons = {}
        cands = sorted(set(self.nodes) | {e.svc for e in ev})
        his = [e.hi for e in ev if e.etype != "traffic"]
        e_sys = float(np.quantile(his, 0.1)) if his else 0.0
        byid = {e.eid: e for e in ev}
        tot = sum(e.weight for e in ev) or 1.0
        out = {}
        for s in cands:
            loc = [e for e in ev if (e.svc == s or e.peer == s)]
            orig = [e for e in loc if e.etype in ORIGIN_TYPES] or loc
            onset_root = (min(e.lo for e in orig), min(e.hi for e in orig)) if orig else None
            if onset_root is not None and onset_root[0] > onset_root[1]:
                onset_root = (onset_root[1], onset_root[1])
            expl, n_ok, n_prop, groups = [], 0.0, 0.0, {}
            w_s = {}
            for e in loc:
                if e.etype in ORIGIN_TYPES or e.etype == "error":
                    for tr_, t_ in e.witnesses.items():
                        if tr_ not in w_s or t_ < w_s[tr_]:
                            w_s[tr_] = t_
            for e in ev:
                p, d, ok = self.explain(e, s, onset_root)
                if cfg.instance and d is not None and d > 0 and w_s and e.witnesses:
                    we = e.witnesses
                    if cfg.inst_time:
                        hit = sum(1 for tr_, t_ in we.items() if tr_ in w_s and w_s[tr_] <= t_ + cfg.inst_tol)
                    else:
                        hit = sum(1 for tr_ in we if tr_ in w_s)
                    f = hit / len(we)
                    p = max(p * (cfg.inst_floor + (1 - cfg.inst_floor) * f), cfg.eps0)
                rel = cfg.reliability.get(e.feature, 1.0)
                gain = e.weight * rel * (1.0 if e.etype in ORIGIN_TYPES else cfg.w_sym) * math.log(p / cfg.eps0)
                if cfg.temporal and d == 0 and e.etype in ORIGIN_TYPES and e.lo > e_sys + cfg.tol_origin:
                    gain *= cfg.kappa_late
                if d == 0 and e.etype == "net" and cfg.edge_consistency:
                    gain *= 0.5 + 0.5 * self._consistency(tested_edges, ev, s, e.modality)
                gk = (e.svc, e.peer, e.modality, e.etype) if cfg.group else e.eid
                groups[gk] = max(groups.get(gk, 0.0), gain)
                if d is not None:
                    expl.append((e.eid, d, ok, gain))
                    if d > 0:
                        n_prop += e.weight
                        n_ok += e.weight * ok
            sc = sum(groups.values())
            if not loc:
                sc += math.log(cfg.silent)
            out[s] = {"score": sc, "explained": expl,
                      "coverage": sum(byid[i].weight for i, *_ in expl if i in byid) / tot,
                      "temporal_ok": (n_ok / n_prop) if n_prop > 0 else 1.0, "n_local": len(loc),
                      "local_modalities": len({e.modality for e in loc}), "onset_root": onset_root}
        return out
