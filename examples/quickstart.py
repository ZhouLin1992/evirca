"""Diagnose synthetic incidents and accept or abstain with a risk guarantee.

    python examples/quickstart.py
"""
import numpy as np

from evirca import EviRCA, SelectiveDiagnoser, evidence_report
from evirca.report import to_markdown
from evirca.synthetic import make_dataset

dataset = make_dataset(n_incidents=60, seed=0)
rca = EviRCA()

diagnoses, roots = [], []
for cid in dataset.ids():
    incident = dataset.incident(cid)
    graph = dataset.graph(incident.system)
    d = rca.diagnose(incident, graph, dataset.reference_for(incident))
    diagnoses.append(d)
    roots.append(incident.root_cause)

acc = np.mean([d.top == r for d, r in zip(diagnoses, roots)])
print(f"\nAC@1 = {acc:.2f}\n")

# evidence report of the first incident
first = dataset.incident(dataset.ids()[0])
print(to_markdown(evidence_report(diagnoses[0], dataset.graph(first.system),
                                  ground_truth={"root": first.root_cause, "fault": first.fault_type})))

# calibrate the accept/abstain threshold on 45 incidents and decide on the remaining ones
selector = SelectiveDiagnoser(target_risk=0.2, delta=0.1, alpha=0.1).fit(diagnoses[:45], roots[:45])
decisions = [selector.decide(d) for d in diagnoses[45:]]
print(f"threshold = {selector.threshold:.3f}; accepted {sum(x['accepted'] for x in decisions)} of {len(decisions)}")
for x in decisions[:5]:
    print(x)
