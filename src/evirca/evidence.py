"""Evidence items exchanged between agents and the propagation semantics of evidence types."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

# Evidence types that can identify the origin of a fault.
ORIGIN_TYPES = frozenset({"resource", "self", "net", "transition"})
# Evidence that can only be explained by a fault at the service itself (or an endpoint of the edge).
LOCAL_ONLY_TYPES = frozenset({"resource", "self", "net"})
# Symptoms that propagate from a faulty callee to its callers.
UPSTREAM_TYPES = frozenset({"latency", "error", "missing", "flow", "transition"})
# Effects that propagate in both directions and carry little information.
WEAK_TYPES = frozenset({"traffic"})

# Probability that a root cause at a callee produces the evidence at a caller (pi_up).
PROPAGATION_PROB = {"latency": 0.8, "error": 0.8, "missing": 0.8, "flow": 0.8, "transition": 0.6, "traffic": 0.1}
# Probability that a root cause at the evidence service produces the evidence (pi_loc).
LOCAL_PROB = {"resource": 1.0, "self": 1.0, "net": 1.0, "transition": 1.0,
              "latency": 0.8, "error": 0.8, "missing": 0.8, "flow": 0.8, "traffic": 0.1}


@dataclass
class Evidence:
    """A typed, time-stamped observation produced by a perception agent.

    Attributes:
        svc: service that exhibits the anomaly.
        modality: ``"metric"``, ``"log"`` or ``"trace"``.
        etype: evidence type (``resource``, ``self``, ``net``, ``transition``, ``latency``, ``error``,
            ``missing``, ``flow`` or ``traffic``).
        feature: metric name, log statement, code-path transition or edge feature.
        strength: calibrated effect size (positive, capped at 30).
        lo, hi: interval (seconds relative to the alarm time) that contains the onset.
        pval: p-value of the test that produced the item.
        peer: other endpoint for edge evidence.
        detail: test statistics; ``detail["witness"]`` maps trace ids to the time at which the anomaly
            is observed in that request.
        eid: index of the item within its incident.
    """

    svc: str
    modality: str
    etype: str
    feature: str
    strength: float
    lo: float
    hi: float
    pval: float = 0.0
    peer: str = ""
    detail: dict = field(default_factory=dict)
    eid: int = -1

    @property
    def weight(self) -> float:
        return 1.0 - math.exp(-self.strength / 8.0)

    @property
    def witnesses(self) -> dict:
        return self.detail.get("witness", {})

    def to_dict(self) -> dict:
        d = {"service": self.svc, "peer": self.peer, "modality": self.modality, "type": self.etype,
             "feature": self.feature, "strength": round(float(self.strength), 3),
             "onset": [round(float(self.lo), 2), round(float(self.hi), 2)], "p_value": float(self.pval),
             "n_witness_requests": len(self.witnesses)}
        return d
