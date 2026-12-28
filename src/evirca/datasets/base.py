"""In-memory incident collections with the interface used by the runner and the experiment suite."""
from __future__ import annotations

import networkx as nx
import pandas as pd

from ..data import Incident, Reference


class IncidentDataset:
    """A collection of incidents of one or more systems.

    Args:
        incidents: incidents with ground truth (``root_cause``, ``fault_type``; ``indicator`` optional).
        graphs: system name -> caller -> callee dependency graph.
        references: reference statistics keyed by incident group or by system name.
        entries: system name -> entry service (used by some baselines).

    Any object with the same methods (``ids``, ``incident``, ``meta``, ``reference_for``, ``graph``, ``subset``,
    ``entry``, ``official_ranks`` and the ``graphs`` attribute) can be passed to :mod:`evirca.runner` and to the
    experiment suite; :class:`evirca.datasets.PreparedNezha` is another implementation.
    """

    def __init__(self, incidents: list, graphs: dict, references: dict | None = None, entries: dict | None = None):
        self._incidents = {i.id: i for i in incidents}
        self.graphs = dict(graphs)
        self.references = dict(references or {})
        self.entries = dict(entries or {})
        self.index = pd.DataFrame([{"id": i.id, "system": i.system, "group": i.group or i.system,
                                    "alarm_time": i.alarm_time, "root": i.root_cause, "ftype": i.fault_type,
                                    "indicator": i.indicator or ""} for i in incidents])

    def __len__(self) -> int:
        return len(self._incidents)

    def ids(self, systems=None) -> list:
        if systems is None:
            return list(self._incidents)
        return [i for s in systems for i in self.index[self.index.system == s].id]

    def incident(self, cid: str) -> Incident:
        return self._incidents[cid]

    def meta(self, cid: str) -> pd.Series:
        return self.index[self.index.id == cid].iloc[0]

    def reference_for(self, incident: Incident) -> Reference | None:
        return self.references.get(incident.group) or self.references.get(incident.system)

    def graph(self, system: str) -> nx.DiGraph:
        return self.graphs[system]

    def subset(self, cid: str) -> str:
        return str(self.meta(cid).group)

    def entry(self, system: str) -> str | None:
        return self.entries.get(system)

    def official_ranks(self, level: str = "service"):
        return None
