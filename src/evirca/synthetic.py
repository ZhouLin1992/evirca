"""Synthetic microservice incidents for tests, examples and quick experiments.

Requests are simulated individually on a small service topology: every request produces a span tree, start and
end log statements per span, and the services expose per-minute pod metrics. A fault injected into one service
(network delay, CPU saturation or exceptions) is active for a fixed duration after the alarm time and propagates to
the callers of the faulty service through the call tree.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd

from .data import Incident, Reference
from .datasets.base import IncidentDataset
from .indicators import CPU_METRIC, NETWORK_INDICATOR
from .reference import metric_null_distributions, window_stats
from .telemetry import prepare_spans

# request type -> call tree (service, children)
REQUEST_TYPES = {
    "browse": ("frontend", (("catalog", (("inventory", ()),)),)),
    "checkout": ("frontend", (("orders", (("payment", ()), ("inventory", ()))),)),
    "cart": ("frontend", (("orders", (("inventory", ()),)),)),
    "login": ("frontend", (("users", ()),)),
}
REQUEST_SHARES = {"browse": 0.4, "checkout": 0.2, "cart": 0.25, "login": 0.15}
SERVICE_MS = {"frontend": 4.0, "orders": 6.0, "catalog": 5.0, "users": 3.0, "payment": 8.0, "inventory": 4.0}
FAULT_TYPES = ("network_delay", "cpu_contention", "exception")


@dataclass
class SyntheticConfig:
    rate: float = 6.0                 # requests per second
    net_ms: float = 0.6               # network latency of one call (ms)
    delay_ms: float = 150.0           # injected network delay (ms)
    cpu_factor: float = 6.0           # slowdown of the processing time under CPU contention
    cpu_increase: float = 55.0        # CPU usage increase (percentage points)
    error_share: float = 0.6          # share of failing requests under an exception fault
    fault_duration: float = 180.0     # seconds
    before: float = 120.0             # telemetry kept before the alarm (s)
    after: float = 180.0              # telemetry kept after the alarm (s)
    seed: int = 0


def _tree_services(tree, out=None):
    out = [] if out is None else out
    svc, children = tree
    out.append(svc)
    for c in children:
        _tree_services(c, out)
    return out


class SyntheticSystem:
    """Request-level simulator of a six-service shop with a configurable fault."""

    def __init__(self, config: SyntheticConfig | None = None):
        self.cfg = config or SyntheticConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self._ids = 0
        self.services = sorted(SERVICE_MS)
        self.graph = nx.DiGraph()
        for tree in REQUEST_TYPES.values():
            self._add_edges(tree)

    def _add_edges(self, tree):
        svc, children = tree
        self.graph.add_node(svc)
        for c in children:
            self.graph.add_edge(svc, c[0])
            self._add_edges(c)

    def _new_id(self) -> str:
        self._ids += 1
        return f"{self._ids:012x}"

    # ------------------------------------------------------------------------------------------ requests
    def _active(self, fault, svc, t) -> bool:
        return fault is not None and fault["root"] == svc and fault["t0"] <= t < fault["t0"] + self.cfg.fault_duration

    def _call(self, tree, op, t, parent, trace, spans, logs, fault):
        cfg, rng = self.cfg, self.rng
        svc, children = tree
        span = self._new_id()
        active = self._active(fault, svc, t)
        own = SERVICE_MS[svc] * rng.lognormal(0.0, 0.2) / 1e3
        if active and fault["type"] == "cpu_contention":
            own *= cfg.cpu_factor * rng.uniform(0.8, 1.2)
        delay = cfg.delay_ms * rng.uniform(0.8, 1.2) / 1e3 if active and fault["type"] == "network_delay" else 0.0
        handler = f"{svc}.{op.capitalize()}Handler"
        cursor = t + delay / 2
        logs.append((cursor + 1e-4, svc, trace, span, "INFO", f"{handler}#12"))
        cursor += own / 2
        failed = False
        if active and fault["type"] == "exception" and rng.random() < cfg.error_share:
            logs.append((cursor, svc, trace, span, "ERROR", f"{handler}#57"))
            failed = True
        else:
            for child in children:
                c_end, c_failed = self._call(child, op, cursor + cfg.net_ms / 2e3, span, trace, spans, logs, fault)
                cursor = c_end + cfg.net_ms / 2e3
                if c_failed:
                    logs.append((cursor, svc, trace, span, "WARN", f"{svc}.{op.capitalize()}Client#88"))
                    failed = True
                    break
            if not failed:
                logs.append((cursor + own / 2 - 1e-4, svc, trace, span, "INFO", f"{handler}#40"))
        end = cursor + own / 2 + delay / 2
        spans.append((trace, span, parent, svc, op, t, end))
        return end, failed

    def simulate(self, t_lo: float, t_hi: float, fault: dict | None = None):
        """Spans and logs of all requests that start in ``[t_lo, t_hi)``."""
        n = self.rng.poisson(self.cfg.rate * (t_hi - t_lo))
        starts = np.sort(self.rng.uniform(t_lo, t_hi, n))
        kinds = self.rng.choice(list(REQUEST_SHARES), size=n, p=list(REQUEST_SHARES.values()))
        spans, logs = [], []
        for t, kind in zip(starts, kinds):
            self._call(REQUEST_TYPES[kind], kind, float(t), "-1", self._new_id(), spans, logs, fault)
        sp = prepare_spans(pd.DataFrame(spans, columns=["trace", "span", "parent", "svc", "op", "start", "end"]))
        lg = pd.DataFrame(logs, columns=["t", "svc", "trace", "span", "level", "key"]).sort_values("t")
        return sp, lg.reset_index(drop=True)

    # ------------------------------------------------------------------------------------------- metrics
    def _visit_share(self) -> dict:
        share = dict.fromkeys(self.services, 0.0)
        for kind, tree in REQUEST_TYPES.items():
            for s in _tree_services(tree):
                share[s] += REQUEST_SHARES[kind]
        return share

    def _subtree_ms(self, svc) -> float:
        return SERVICE_MS[svc] + sum(self._subtree_ms(c) + self.cfg.net_ms for c in self.graph.successors(svc))

    def metrics(self, t_lo: float, t_hi: float, faults=()) -> dict:
        """Per-minute pod metrics on ``[t_lo, t_hi)``: ``service -> DataFrame`` with a ``timestamp`` column."""
        cfg, rng = self.cfg, self.rng
        ts = np.arange(math.floor(t_lo / 60) * 60, t_hi, 60.0)
        n = len(ts)
        share = self._visit_share()
        out = {}
        for s in self.services:
            work = cfg.rate * share[s] * (1 + 0.05 * rng.standard_normal(n))
            lat = self._subtree_ms(s) * 1.4 / 1e3 * (1 + 0.05 * rng.standard_normal(n))
            client = max(self._subtree_ms(s) - SERVICE_MS[s], 0.0) * 1.4 / 1e3 * (1 + 0.05 * rng.standard_normal(n))
            out[s] = {"timestamp": ts, "CpuUsageRate(%)": 8 + 0.9 * work + rng.normal(0, 1.0, n),
                      "MemoryUsageRate(%)": 35 + rng.normal(0, 0.5, n),
                      "PodServerLatencyP90(s)": lat, "PodServerLatencyP99(s)": lat * 1.3,
                      "PodClientLatencyP90(s)": client, "PodSuccessRate(%)": 100 - np.abs(rng.normal(0, 0.05, n)),
                      "PodWorkload(Ops)": work,
                      "NetworkReceiveBytes": work * 2000 * (1 + 0.05 * rng.standard_normal(n)),
                      "NetworkTransmitBytes": work * 2400 * (1 + 0.05 * rng.standard_normal(n))}
        for f in faults:
            on = (ts + 60 > f["t0"]) & (ts < f["t0"] + cfg.fault_duration)
            root = f["root"]
            chain = [root] + sorted(nx.ancestors(self.graph, root))
            if f["type"] == "cpu_contention":
                out[root]["CpuUsageRate(%)"][on] += cfg.cpu_increase
                extra = (cfg.cpu_factor - 1) * SERVICE_MS[root] / 1e3
            elif f["type"] == "network_delay":
                extra = cfg.delay_ms / 1e3
            else:
                extra = 0.0
            for s in chain:
                out[s]["PodServerLatencyP90(s)"][on] += extra
                out[s]["PodServerLatencyP99(s)"][on] += extra * 1.3
                if s != root:
                    out[s]["PodClientLatencyP90(s)"][on] += extra
                if f["type"] == "exception":
                    out[s]["PodSuccessRate(%)"][on] -= 100 * cfg.error_share * share[root] / max(share[s], 1e-9) * 0.5
        return {s: pd.DataFrame(v) for s, v in out.items()}

    # ------------------------------------------------------------------------------------------ incidents
    def incident(self, root: str, fault_type: str, alarm_time: float, metrics: dict, cid: str | None = None,
                 system: str = "synthetic") -> Incident:
        cfg = self.cfg
        fault = {"root": root, "type": fault_type, "t0": alarm_time}
        spans, logs = self.simulate(alarm_time - cfg.before, alarm_time + cfg.after, fault)
        met = {s: d[(d.timestamp >= alarm_time - 420) & (d.timestamp <= alarm_time + 300)].reset_index(drop=True)
               for s, d in metrics.items()}
        indicator = {"cpu_contention": CPU_METRIC, "network_delay": NETWORK_INDICATOR}.get(fault_type, "")
        return Incident(id=cid or f"{system}_{root}_{fault_type}_{int(alarm_time)}", alarm_time=alarm_time,
                        spans=spans, logs=logs, metrics=met, system=system, group=system, root_cause=root,
                        fault_type=fault_type, indicator=indicator)


def make_dataset(n_incidents: int = 9, seed: int = 0, config: SyntheticConfig | None = None,
                 start: float = 1.7e9, spacing: float = 1200.0, history: float = 4 * 3600.0) -> IncidentDataset:
    """A synthetic dataset with ``n_incidents`` incidents, a fault-free reference and the dependency graph.

    Root services and fault types cycle over the non-entry services and :data:`FAULT_TYPES`.
    """
    cfg = config or SyntheticConfig(seed=seed)
    sim = SyntheticSystem(cfg)
    roots = [s for s in sim.services if s != "frontend"]
    t_first = start + history
    plan = [(roots[(k * 2) % len(roots)], FAULT_TYPES[k % len(FAULT_TYPES)], t_first + k * spacing)
            for k in range(n_incidents)]
    faults = [{"root": r, "type": ft, "t0": t0} for r, ft, t0 in plan]
    metrics = sim.metrics(start, t_first + n_incidents * spacing + 600, faults)
    incidents = [sim.incident(r, ft, t0, metrics) for r, ft, t0 in plan]
    normal_spans, normal_logs = sim.simulate(start + 600, start + 660)
    corpus = [window_stats(normal_logs, normal_spans, normal_logs.t.min(), normal_logs.t.max() + 1e-6)]
    for k in range(4):
        lo = start + 1200 + k * 900
        sp, lg = sim.simulate(lo, lo + 120)
        corpus.append(window_stats(lg, sp, lo, lo + 120))
    for inc in incidents:
        corpus.append(window_stats(inc.logs, inc.spans, inc.logs.t.min(), inc.alarm_time))
    reference = Reference(normal={"spans": normal_spans, "logs": normal_logs}, corpus=corpus,
                          metric_null=metric_null_distributions(metrics, [f["t0"] for f in faults]))
    return IncidentDataset(incidents, {"synthetic": sim.graph}, {"synthetic": reference},
                           {"synthetic": "frontend"})
