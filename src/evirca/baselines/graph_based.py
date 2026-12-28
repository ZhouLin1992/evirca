"""Graph- and causality-based baselines: MicroRCA, CIRCA and PC-PageRank."""
from __future__ import annotations

import networkx as nx
import numpy as np

from .features import anomaly_score, latency_series


def microrca(F, G, entry) -> dict:
    """Personalised PageRank on the call graph with latency-correlation weights and anomaly personalisation."""
    nodes = list(G.nodes())
    L = {s: latency_series(F, s) for s in nodes}
    an = {s: anomaly_score(F, s) for s in nodes}
    root = L.get(entry)
    H = nx.DiGraph()
    for u, v in G.edges():
        if L.get(u) is not None and L.get(v) is not None and np.std(L[u]) > 0 and np.std(L[v]) > 0:
            w = abs(np.corrcoef(L[u], L[v])[0, 1])
        else:
            w = 0.01
        H.add_edge(u, v, weight=max(w, 0.01))
    pers = {}
    for s in H.nodes():
        c = 1.0
        if root is not None and L.get(s) is not None and np.std(L[s]) > 0 and np.std(root) > 0:
            c = abs(np.corrcoef(L[s], root)[0, 1])
        pers[s] = max(an.get(s, 0) * c, 1e-6)
    if H.number_of_nodes() == 0:
        return an
    return nx.pagerank(H, alpha=0.85, personalization=pers, weight="weight")


def circa(F, G, entry=None) -> dict:
    """Regression-based hypothesis testing: residual of a service's latency given its callees' latencies."""
    pre = F["bins_pre"]
    sc = {}
    for v in G.nodes():
        y = latency_series(F, v)
        if y is None:
            sc[v] = anomaly_score(F, v) * 1e-3
            continue
        pars = [p for p in G.successors(v) if latency_series(F, p) is not None]
        if pars and pre.sum() >= 4:
            X = np.column_stack([latency_series(F, p) for p in pars])
            Xa = np.column_stack([np.ones(len(y)), X])
            A = Xa[pre]
            beta = np.linalg.solve(A.T @ A + 1e-2 * np.eye(Xa.shape[1]), A.T @ y[pre])
            r = y - Xa @ beta
        else:
            r = y - np.median(y[pre]) if pre.any() else y - y.mean()
        sd = np.std(r[pre]) + 1e-6 if pre.sum() >= 2 else np.std(r) + 1e-6
        sc[v] = float(np.max(np.abs(r[~pre])) / sd) if (~pre).any() else 0.0
    # descendant adjustment: small bonus for services whose callers are anomalous
    return {v: sc[v] + 1e-3 * max([sc.get(c, 0) for c in G.predecessors(v)], default=0) for v in sc}


def pc_pagerank(F, G, entry=None, alpha: float = 0.05) -> dict:
    """PC causal discovery on service latency series and personalised PageRank from effects to causes."""
    from causallearn.search.ConstraintBased.PC import pc
    nodes = [s for s in G.nodes() if latency_series(F, s) is not None and np.std(latency_series(F, s)) > 0]
    an = {s: anomaly_score(F, s) for s in G.nodes()}
    if len(nodes) < 3:
        return an
    X = np.column_stack([latency_series(F, s) for s in nodes])
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    try:
        M = pc(X, alpha, "fisherz", show_progress=False).G.graph
    except Exception:
        return an
    H = nx.DiGraph()
    H.add_nodes_from(nodes)
    n = len(nodes)
    for i in range(n):
        for j in range(n):
            if M[j, i] == 1 and M[i, j] == -1:          # i -> j: walk from the effect j to the cause i
                H.add_edge(nodes[j], nodes[i])
            elif M[i, j] == -1 and M[j, i] == -1:       # undirected
                H.add_edge(nodes[i], nodes[j])
                H.add_edge(nodes[j], nodes[i])
    if H.number_of_edges() == 0:
        return an
    pr = nx.pagerank(H, alpha=0.85, personalization={s: max(an.get(s, 0), 1e-6) for s in H.nodes()})
    return {s: pr.get(s, 0) + 1e-9 * an.get(s, 0) for s in G.nodes()}
