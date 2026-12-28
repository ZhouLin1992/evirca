"""Evidence reports that link a diagnosis to evidence items, propagation paths and witness requests."""
from __future__ import annotations

import json

import networkx as nx

from .indicators import rank_indicators


def evidence_report(diagnosis, graph: nx.DiGraph, max_items: int = 6, ground_truth: dict | None = None) -> dict:
    ranking, final, hyps = diagnosis.ranking, diagnosis.scores, diagnosis.hypotheses
    top = ranking[0]
    byid = {e.eid: e for e in diagnosis.evidence}
    h = hyps[top]
    local, prop = [], []
    for eid, dist, ok, gain in sorted(h["explained"], key=lambda x: -x[3]):
        if gain <= 0:
            continue
        e = byid[eid]
        item = {"service": e.svc, "peer": e.peer, "modality": e.modality, "type": e.etype, "feature": e.feature,
                "strength": round(float(e.strength), 2), "onset_s": [round(float(e.lo), 1), round(float(e.hi), 1)],
                "gain": round(float(gain), 2)}
        if dist == 0:
            local.append(item)
        else:
            if e.svc in graph and top in graph and nx.has_path(graph, e.svc, top):
                path = nx.shortest_path(graph, e.svc, top)
            else:
                path = [e.svc, top]
            item.update({"call_path": path, "temporally_admissible": bool(ok)})
            prop.append(item)
    wit = diagnosis.witness_paths.get(top)
    report = {
        "incident": diagnosis.incident_id,
        "diagnosis": top,
        "runner_up": ranking[1] if len(ranking) > 1 else None,
        "score": round(float(final[top]), 3),
        "score_runner_up": round(float(final[ranking[1]]), 3) if len(ranking) > 1 else None,
        "inner_service_indicators": [x[1] for x in rank_indicators(ranking, diagnosis.evidence) if x[0] == top][:3],
        "local_evidence": local[:max_items],
        "propagated_symptoms": prop[:max_items],
        "request_level_votes": round(float(h.get("instance_votes", 0.0)), 2),
        "witness_request": None if wit is None else {
            "trace": wit[0],
            "anomalous_services_in_time_order": [(s, round(float(t - wit[1][0][1]), 4)) for s, t in wit[1]]},
        "verification": {k: round(float(v), 3) for k, v in h.get("verification", {}).items()},
    }
    if ground_truth:
        report["ground_truth"] = ground_truth
    return report


def to_json(report: dict) -> str:
    return json.dumps(report, indent=2, default=str)


def to_markdown(report: dict) -> str:
    lines = [f"## Incident {report['incident']}", "",
             f"**Diagnosis:** {report['diagnosis']} (score {report['score']}; runner-up {report['runner_up']}, "
             f"score {report['score_runner_up']})", ""]
    if report["inner_service_indicators"]:
        lines += [f"**Inner-service indicator:** {report['inner_service_indicators'][0]}", ""]
    if report["local_evidence"]:
        lines += ["| Local evidence | Modality | Type | Strength | Onset (s) |", "|---|---|---|---|---|"]
        for it in report["local_evidence"]:
            name = it["feature"] + (f" ({it['service']} - {it['peer']})" if it["peer"] else "")
            lines.append(f"| {name} | {it['modality']} | {it['type']} | {it['strength']} | {it['onset_s']} |")
        lines.append("")
    if report["propagated_symptoms"]:
        lines += ["| Propagated symptom | Call path | Admissible |", "|---|---|---|"]
        for it in report["propagated_symptoms"]:
            lines.append(f"| {it['service']}: {it['feature']} | {' -> '.join(it['call_path'])} | "
                         f"{'yes' if it['temporally_admissible'] else 'no'} |")
        lines.append("")
    w = report.get("witness_request")
    if w:
        seq = ", ".join(f"{s} (+{dt:.3f} s)" for s, dt in w["anomalous_services_in_time_order"])
        lines += [f"**Witness request** `{w['trace']}`: {seq}", ""]
    if report["verification"]:
        lines += ["**Verification:** " + ", ".join(f"{k} = {v}" for k, v in report["verification"].items()), ""]
    return "\n".join(lines)
