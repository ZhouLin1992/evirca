"""Inner-service localisation by fault-signature parsimony."""
from __future__ import annotations

CPU_METRIC = "CpuUsageRate(%)"
MEMORY_METRIC = "MemoryUsageRate(%)"
NETWORK_INDICATOR = "NetworkP90(ms)"
REGION_SEP = " _|_ "


def rank_indicators(ranking, evidence, top_services: int = 5, cpu_metric: str = CPU_METRIC,
                    memory_metric: str = MEMORY_METRIC) -> list:
    """Rank candidate indicators of the top-ranked services by how much local evidence they explain.

    Candidates are CPU usage, network delay, memory usage and code regions delimited by broken transitions
    (``"<a> _|_ <b>"``). Returns ``(service, indicator)`` pairs in rank order.
    """
    out = []
    for s in ranking[:top_services]:
        loc = [e for e in evidence if e.svc == s or e.peer == s]

        def w(types, feat=None, loc=loc):
            return max([e.weight for e in loc if e.etype in types and (feat is None or e.feature == feat)] or [0.0])

        cand = {}
        cpu = w({"resource"}, cpu_metric)
        if cpu > 0 or w({"self"}) > 0:
            cand[cpu_metric] = 2.0 * cpu + 0.5 * w({"self"}) + 0.5 * w({"net"}) * (cpu > 0)
        if w({"net"}) > 0:
            cand[NETWORK_INDICATOR] = w({"net"}) + 0.25 * w({"latency"})
        mem = w({"resource"}, memory_metric)
        if mem > 0:
            cand[memory_metric] = mem
        code_context = 0.5 * w({"missing", "error", "flow"})
        for e in loc:
            if e.etype == "transition":
                k = e.detail["a"] + REGION_SEP + e.detail["b"]
                sc = e.weight + code_context + (0.2 if e.detail.get("view") == "plain" else 0.0)
                cand[k] = max(cand.get(k, 0.0), sc)
        out += [(s, k) for k, _ in sorted(cand.items(), key=lambda kv: -kv[1])]
    return out


def indicator_hit(pairs, root, indicator: str, k: int) -> bool:
    """Whether the ground-truth indicator of ``root`` is among the top-``k`` pairs. Code regions are given as
    ``"<statement a>_<statement b>"`` and match when both statements occur in the predicted transition."""
    parts = indicator.split("_")
    for s, ind in pairs[:k]:
        if s != root:
            continue
        if len(parts) == 1 and parts[0] == ind:
            return True
        if len(parts) == 2 and REGION_SEP in ind:
            a, b = ind.split(REGION_SEP)
            if parts[0] in a and parts[1] in b:
                return True
    return False
