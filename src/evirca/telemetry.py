"""Telemetry normalisation: span tables, derived timing features and span-local event sequences.

Canonical span columns: ``trace, span, parent, svc, op, start, end`` (times in seconds).
Canonical log columns: ``t, svc, trace, span, level, key`` (``level`` in {INFO, WARN, ERROR}; ``key`` is the
statement identifier, e.g. a logger name with line number or a masked message template).
Metrics: a mapping ``service -> DataFrame`` with a ``timestamp`` column (seconds) and one column per metric.
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

SPAN_COLUMNS = ("trace", "span", "parent", "svc", "op", "start", "end")
LOG_COLUMNS = ("t", "svc", "trace", "span", "level", "key")


def _rename(df: pd.DataFrame, columns: dict | None) -> pd.DataFrame:
    return df.rename(columns=columns) if columns else df


def prepare_spans(df: pd.DataFrame, columns: dict | None = None) -> pd.DataFrame:
    """Normalise a span table and derive ``dur`` (ms), ``psvc``/``pop`` (parent service and operation),
    ``excl`` (exclusive time, ms) and ``kind`` (``server``, ``client`` or ``internal``).

    ``columns`` optionally maps source column names to the canonical names. Root spans get ``psvc = "ROOT"``.
    """
    df = _rename(df, columns)
    missing = [c for c in SPAN_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"span table lacks columns {missing}")
    df = df.drop_duplicates("span")
    sp = pd.DataFrame({"trace": df.trace.astype(str).values, "span": df.span.astype(str).values,
                       "parent": df.parent.astype(str).values, "svc": df.svc.astype(str).values,
                       "op": df.op.astype(str).values, "start": df.start.values.astype(float),
                       "end": df.end.values.astype(float)})
    sp["dur"] = (sp.end - sp.start) * 1e3
    idx = pd.Series(np.arange(len(sp)), index=sp.span.values)
    pidx = idx.reindex(sp.parent.values).values
    has_par = ~np.isnan(pidx)
    pidx_i = np.where(has_par, pidx, -1).astype(int)
    sp["psvc"] = np.where(has_par, sp.svc.values[np.maximum(pidx_i, 0)], "ROOT")
    sp["pop"] = np.where(has_par, sp.op.values[np.maximum(pidx_i, 0)], "")
    # exclusive time: duration minus the union of the children's intervals clipped to the parent interval
    st, en = sp.start.values, sp.end.values
    covered = np.zeros(len(sp))
    child_cross = np.zeros(len(sp), dtype=bool)
    order = np.lexsort((st, pidx_i))
    cur, cs, ce, acc = -2, 0.0, 0.0, 0.0
    svc = sp.svc.values
    for i in order:
        p = pidx_i[i]
        if p < 0:
            continue
        a, b = max(st[i], st[p]), min(en[i], en[p])
        if b <= a:
            continue
        if p != cur:
            if cur >= 0:
                covered[cur] = acc + max(0.0, ce - cs)
            cur, cs, ce, acc = p, a, b, 0.0
        elif a > ce:
            acc += ce - cs
            cs, ce = a, b
        else:
            ce = max(ce, b)
        if svc[i] != svc[p]:
            child_cross[p] = True
    if cur >= 0:
        covered[cur] = acc + max(0.0, ce - cs)
    sp["excl"] = np.maximum(0.0, sp.dur.values - covered * 1e3)
    kind = np.where(child_cross, "client", "internal")
    sp["kind"] = np.where(sp.psvc.values != sp.svc.values, "server", kind)
    return sp


def prepare_logs(df: pd.DataFrame, columns: dict | None = None) -> pd.DataFrame:
    """Normalise a log table to the canonical columns and sort it by time."""
    df = _rename(df, columns)
    missing = [c for c in LOG_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"log table lacks columns {missing}")
    out = pd.DataFrame({"t": df.t.values.astype(float), "svc": df.svc.astype(str).values,
                        "trace": df.trace.astype(str).values, "span": df.span.astype(str).values,
                        "level": df.level.astype(str).str.upper().values, "key": df.key.astype(str).values})
    return out.sort_values("t").reset_index(drop=True)


def server_self(sp: pd.DataFrame) -> pd.DataFrame:
    """Server self time: span duration minus the union of the service's own outgoing calls (ms)."""
    idx = pd.Series(np.arange(len(sp)), index=sp.span.values)
    par = idx.reindex(sp.parent.values).values
    par = np.where(np.isnan(par), -1, par).astype(int)
    kind, svc = sp.kind.values, sp.svc.values
    st, en = sp.start.values, sp.end.values
    cl = np.where(kind == "client")[0]
    owner = par[cl].copy()
    for _ in range(15):
        m = (owner >= 0) & (kind[np.maximum(owner, 0)] != "server")
        if not m.any():
            break
        owner[m] = par[owner[m]]
    ok = owner >= 0
    cl, owner = cl[ok], owner[ok]
    ok = svc[cl] == svc[owner]
    cl, owner = cl[ok], owner[ok]
    covered = np.zeros(len(sp))
    order = np.lexsort((st[cl], owner))
    cur, cs, ce, acc = -1, 0.0, 0.0, 0.0
    for j in order:
        i, p = cl[j], owner[j]
        a, b = max(st[i], st[p]), min(en[i], en[p])
        if b <= a:
            continue
        if p != cur:
            if cur >= 0:
                covered[cur] = acc + (ce - cs)
            cur, cs, ce, acc = p, a, b, 0.0
        elif a > ce:
            acc += ce - cs
            cs, ce = a, b
        else:
            ce = max(ce, b)
    if cur >= 0:
        covered[cur] = acc + (ce - cs)
    srv = np.where(kind == "server")[0]
    return pd.DataFrame({"svc": svc[srv], "op": sp.op.values[srv], "trace": sp.trace.values[srv],
                         "start": st[srv], "psvc": sp.psvc.values[srv], "dur": sp.dur.values[srv],
                         "self": np.clip(sp.dur.values[srv] - covered[srv] * 1e3, 0, None)})


def edge_gaps(sp: pd.DataFrame) -> pd.DataFrame:
    """Network/queueing gap of every caller -> callee call: client time not covered by the server span (ms)."""
    par = sp.set_index("span")
    cs = sp[(sp.kind == "server") & (sp.psvc != "ROOT")]
    return pd.DataFrame({"c": cs.psvc.values, "s": cs.svc.values, "op": cs.op.values, "trace": cs.trace.values,
                         "start": cs.start.values, "gap": par.excl.reindex(cs.parent.values).values}).dropna()


def build_graph(spans_list) -> nx.DiGraph:
    """Service dependency graph (caller -> callee) from one or more prepared span tables."""
    G = nx.DiGraph()
    for sp in spans_list:
        if sp is None:
            continue
        e = sp[(sp.kind == "server") & (sp.psvc != "ROOT")][["psvc", "svc"]].drop_duplicates()
        G.add_edges_from(map(tuple, e.values))
        G.add_nodes_from(sp.svc.unique())
    if "ROOT" in G:
        G.remove_node("ROOT")
    return G


def op_event(op) -> str:
    seg = [p for p in str(op).split("/") if p]
    return (seg[-1] if seg else str(op)) + " start"


def event_table(logs, spans, child_starts=True):
    """Span-local event sequences: span start, statements emitted in the span, starts of child spans in the
    same service (optional) and span end, ordered in time within each span."""
    parts = []
    if logs is not None and len(logs):
        parts.append(pd.DataFrame({"t": logs.t.values, "svc": logs.svc.values,
                                   "grp": logs.trace.values + ":" + logs.span.values, "ev": logs.key.values}))
    if spans is not None and len(spans):
        gid = spans.trace.values + ":" + spans.span.values
        pid = spans.trace.values + ":" + spans.parent.values
        names = np.array([op_event(o) for o in spans.op.values], dtype=object)
        parts.append(pd.DataFrame({"t": spans.start.values - 1e-6, "svc": spans.svc.values, "grp": gid, "ev": names}))
        ends = np.array([n[:-6] + " end" for n in names], dtype=object)
        parts.append(pd.DataFrame({"t": spans.end.values + 1e-6, "svc": spans.svc.values, "grp": gid, "ev": ends}))
        same = (spans.psvc.values == spans.svc.values) & child_starts
        parts.append(pd.DataFrame({"t": spans.start.values[same], "svc": spans.svc.values[same],
                                   "grp": pid[same], "ev": names[same]}))
    if not parts:
        return None
    e = pd.concat(parts, ignore_index=True)
    return e.sort_values(["grp", "t"], kind="mergesort").reset_index(drop=True)


def event_pairs(e: pd.DataFrame) -> pd.DataFrame:
    """Directly-follows pairs ``a -> b`` within each span-local sequence."""
    same = e.grp.values[1:] == e.grp.values[:-1]
    return pd.DataFrame({"svc": e.svc.values[:-1][same], "a": e.ev.values[:-1][same],
                         "b": e.ev.values[1:][same], "t": e.t.values[1:][same],
                         "trace": [g.split(":")[0] for g in e.grp.values[1:][same]]})
