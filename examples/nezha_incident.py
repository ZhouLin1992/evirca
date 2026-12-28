"""Diagnose one incident of the Nezha dataset after ``evirca prepare``.

    python examples/nezha_incident.py cache/nezha OB_2022-08-22_043603
"""
import sys

from evirca import EviRCA, evidence_report
from evirca.datasets import PreparedNezha
from evirca.report import to_markdown

cache, cid = sys.argv[1], sys.argv[2]
dataset = PreparedNezha(cache)
incident = dataset.incident(cid)
graph = dataset.graph(incident.system)
diagnosis = EviRCA().diagnose(incident, graph, dataset.reference_for(incident))
truth = {"root": incident.root_cause, "fault": incident.fault_type, "indicator": incident.indicator}
print(to_markdown(evidence_report(diagnosis, graph, ground_truth=truth)))
