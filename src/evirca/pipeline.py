"""End-to-end orchestration of the agents."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import networkx as nx

from .agents import Arbiter, HypothesisAgent, LogAgent, MetricAgent, TraceAgent, VerifierAgent, VerifierState
from .config import EviRCAConfig
from .data import Incident, IncidentContext, Reference
from .indicators import rank_indicators


@dataclass
class EvidenceSet:
    """Output of the perception stage of one incident; it can be cached and re-scored."""

    incident_id: str
    evidence: list
    services: list
    tested_edges: dict
    verifier_state: VerifierState
    seconds: float = 0.0


@dataclass
class Diagnosis:
    """Result of the reasoning stage."""

    incident_id: str
    ranking: list
    scores: dict
    hypotheses: dict
    evidence: list
    witness_paths: dict = field(default_factory=dict)

    @property
    def top(self) -> str:
        return self.ranking[0]

    def rank_of(self, service) -> int:
        return self.ranking.index(service) + 1 if service in self.ranking else 10 ** 6

    def indicators(self, top_services: int = 5) -> list:
        """Inner-service indicators ``(service, indicator)`` of the top-ranked services."""
        return rank_indicators(self.ranking, self.evidence, top_services)


class EviRCA:
    """Evidence-grounded multi-agent root cause analysis.

    >>> rca = EviRCA()
    >>> diagnosis = rca.diagnose(incident, graph, reference)
    >>> diagnosis.ranking[:3]
    """

    def __init__(self, config: EviRCAConfig | None = None):
        self.config = config or EviRCAConfig()
        c = self.config
        self.metric_agent = MetricAgent(c.metric)
        self.trace_agent = TraceAgent(c.trace)
        self.log_agent = LogAgent(c.log)
        self.hypothesis_agent = HypothesisAgent(c.hypothesis)
        self.verifier = VerifierAgent(c.verifier)
        self.arbiter = Arbiter(c.arbiter)

    def context(self, incident: Incident, graph: nx.DiGraph, reference: Reference | None = None,
                **degradations) -> IncidentContext:
        return IncidentContext(incident, graph, reference, **degradations)

    def perceive(self, ctx: IncidentContext) -> EvidenceSet:
        """Run the perception agents and collect the request-level facts used by the verifier."""
        t = time.time()
        agents = set(self.config.agents)
        ev = []
        if "metric" in agents:
            ev += self.metric_agent.run(ctx)
        if "trace" in agents:
            ev += self.trace_agent.run(ctx)
        if "log" in agents:
            ev += self.log_agent.run(ctx)
        for i, e in enumerate(ev):
            e.eid = i
        state = self.verifier.prepare(ctx)
        return EvidenceSet(ctx.incident.id, ev, list(ctx.services), dict(ctx.tested_edges), state, time.time() - t)

    def reason(self, evset: EvidenceSet, graph: nx.DiGraph, evidence_filter=None) -> Diagnosis:
        """Score hypotheses, attribute requests to origins, verify and rank."""
        ev = evset.evidence if evidence_filter is None else [e for e in evset.evidence if evidence_filter(e)]
        hyps = self.hypothesis_agent.score(ev, graph, evset.services, evset.tested_edges)
        state = evset.verifier_state if self.config.arbiter.use_verifier else None
        ranking, final, paths = self.arbiter.decide(hyps, ev, graph, state)
        return Diagnosis(evset.incident_id, ranking, final, hyps, ev, paths)

    def diagnose(self, incident: Incident, graph: nx.DiGraph, reference: Reference | None = None,
                 **degradations) -> Diagnosis:
        ctx = self.context(incident, graph, reference, **degradations)
        return self.reason(self.perceive(ctx), graph)
