"""Incidents, fault-free reference statistics and the per-incident analysis context."""
from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import pandas as pd

BIN_WIDTH = 5.0       # resolution (s) of onset estimation for logs and traces
ANALYSIS_WINDOW = 300.0


@dataclass
class Incident:
    """Telemetry of one incident.

    ``spans`` and ``logs`` follow the canonical schemas of :mod:`evirca.telemetry` (spans must be prepared with
    :func:`evirca.telemetry.prepare_spans`); ``metrics`` maps services to tables with a ``timestamp`` column.
    Ground-truth fields are optional and only used for evaluation.
    """

    id: str
    alarm_time: float
    spans: pd.DataFrame | None = None
    logs: pd.DataFrame | None = None
    metrics: dict | None = None
    system: str = ""
    group: str = ""
    root_cause: str | None = None
    fault_type: str | None = None
    indicator: str | None = None
    extra: dict = field(default_factory=dict)


@dataclass
class Reference:
    """Fault-free reference statistics of a deployment.

    Attributes:
        normal: fault-free telemetry window ``{"spans": DataFrame | None, "logs": DataFrame | None}``.
        corpus: per-window statistics of fault-free windows (see :func:`evirca.reference.window_stats`).
        metric_null: ``(service, metric) -> sorted array`` of the metric deviation statistic at fault-free
            anchor times (see :func:`evirca.reference.metric_null_distributions`).
    """

    normal: dict | None = None
    corpus: list | None = None
    metric_null: dict | None = None


class IncidentContext:
    """Telemetry of an incident restricted to the analysis window, together with reference data and graph.

    Optional degradations reproduce the robustness experiments: ``drop`` removes modalities, ``trace_frac``
    samples a fraction of the traces and ``t0_shift`` moves the alarm time.
    """

    def __init__(self, incident: Incident, graph: nx.DiGraph, reference: Reference | None = None, drop=(),
                 trace_frac: float = 1.0, rng=None, t0_shift: float = 0.0, window: float = ANALYSIS_WINDOW):
        self.incident = incident
        self.t0 = incident.alarm_time + t0_shift
        sp, lg, mt = incident.spans, incident.logs, incident.metrics
        if "trace" in drop:
            sp = None
        if "log" in drop:
            lg = None
        if "metric" in drop:
            mt = None
        if sp is not None and len(sp) == 0:
            sp = None
        t0 = self.t0
        if sp is not None:
            sp = sp[(sp.start > t0 - window) & (sp.start < t0 + window)]
        if lg is not None:
            lg = lg[(lg.t > t0 - window) & (lg.t < t0 + window)]
        if sp is not None and trace_frac < 1.0:
            rng = rng if rng is not None else np.random.default_rng(0)
            tids = sp.trace.unique()
            keep = set(rng.choice(tids, size=max(1, int(len(tids) * trace_frac)), replace=False))
            sp = sp[sp.trace.isin(keep)]
        self.spans, self.logs, self.metrics = sp, lg, mt
        ts = [x for x in [None if sp is None else sp.start.min(), None if lg is None else lg.t.min()] if x is not None]
        te = [x for x in [None if sp is None else sp.start.max(), None if lg is None else lg.t.max()] if x is not None]
        self.Ts = min(ts) if ts else self.t0 - 90
        self.Te = max(te) if te else self.t0 + 90
        reference = reference or Reference()
        self.reference = reference
        self.normal = reference.normal
        self.corpus = reference.corpus
        self.G = graph
        services = set(graph.nodes())
        if sp is not None:
            services |= set(sp.svc)
        if lg is not None:
            services |= set(lg.svc)
        if mt:
            services |= set(mt.keys())
        self.services = sorted(s for s in services if s != "ROOT")
        self.edges_bins = np.arange(self.Ts, self.Te + BIN_WIDTH, BIN_WIDTH)
        self.tb = self.edges_bins[:-1] - self.t0
        self.base_mask = self.edges_bins[1:] <= self.t0
        self.tested_edges = {}
        self.srv = None
        self.gdf = None

    def bin_counts(self, times, bw: float = 10.0, weights=None):
        """Counts on ``bw``-second bins over the analysis window with masks of pre- and post-alarm bins."""
        edges = np.arange(self.Ts, self.Te + 1e-9, bw)
        if len(edges) < 3:
            edges = np.array([self.Ts, self.t0, self.Te])
        c = np.histogram(times, bins=edges, weights=weights)[0].astype(float)
        return c, edges[1:] <= self.t0, edges[:-1] >= self.t0
