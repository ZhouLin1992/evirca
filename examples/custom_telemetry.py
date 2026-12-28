"""Run EviRCA on your own telemetry.

The tables below come from the synthetic simulator, but any source works as long as the columns follow
docs/data_format.md: spans (trace, span, parent, svc, op, start, end), logs (t, svc, trace, span, level, key) and
per-service metric tables with a ``timestamp`` column.

    python examples/custom_telemetry.py
"""
from evirca import EviRCA, Incident, Reference, evidence_report
from evirca.reference import metric_null_distributions, window_stats
from evirca.report import to_markdown
from evirca.synthetic import SyntheticSystem
from evirca.telemetry import build_graph

sim = SyntheticSystem()
t_alarm = 1.7e9 + 3 * 3600

# --- telemetry exported from your observability stack -------------------------------------------------
fault = {"root": "payment", "type": "cpu_contention", "t0": t_alarm}
spans, logs = sim.simulate(t_alarm - 120, t_alarm + 180, fault)          # traces and logs around the alarm
metrics = sim.metrics(t_alarm - 3 * 3600, t_alarm + 600, [fault])        # a few hours of pod metrics
normal_spans, normal_logs = sim.simulate(t_alarm - 7200, t_alarm - 7140)  # a fault-free minute

# --- reference statistics and dependency graph ----------------------------------------------------------
corpus = [window_stats(normal_logs, normal_spans, t_alarm - 7200, t_alarm - 7140)]
for k in range(3):
    lo = t_alarm - 6000 + 900 * k
    sp, lg = sim.simulate(lo, lo + 120)
    corpus.append(window_stats(lg, sp, lo, lo + 120))
reference = Reference(normal={"spans": normal_spans, "logs": normal_logs}, corpus=corpus,
                      metric_null=metric_null_distributions(metrics, [t_alarm]))
graph = build_graph([normal_spans, spans])

# --- diagnosis --------------------------------------------------------------------------------------------
window = {s: m[(m.timestamp >= t_alarm - 420) & (m.timestamp <= t_alarm + 300)] for s, m in metrics.items()}
incident = Incident(id="payment-cpu", alarm_time=t_alarm, spans=spans, logs=logs, metrics=window)
diagnosis = EviRCA().diagnose(incident, graph, reference)
print("ranking:", diagnosis.ranking[:3])
print("indicators:", diagnosis.indicators()[:3])
print(to_markdown(evidence_report(diagnosis, graph)))
