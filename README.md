# EviRCA

**Evidence-grounded multi-agent root cause analysis for cloud-native microservices.**

EviRCA localises the faulty service of an incident, and the resource type or code region inside it, from metrics,
logs and traces. Every conclusion is tied to typed, time-stamped evidence items, an explicit propagation path on the
service dependency graph and concrete witness requests, and every diagnosis comes with a calibrated
accept-or-abstain decision.

The repository contains the reference implementation and the complete experiment suite of the paper
*Evidence-Grounded Multi-Agent Root Cause Analysis for Cloud-Native Microservices Using Causal Dependency Graphs*.

![Architecture](docs/figures/architecture.png)

## Highlights

- **Calibrated perception.** Metric anomalies are tested against empirical null distributions with
  false-discovery-rate control; log anomalies (error bursts, statement shares, broken code-path transitions) are
  calibrated against fault-free reference windows; traces yield server self time, request latency and per-edge gaps.
- **Typed temporal propagation.** Origin evidence (resource usage, self time, network gaps, broken code paths) can
  only be explained locally, while symptoms (latency, errors, missing statements) propagate from callees to callers.
  Explanations must be temporally admissible and are checked against the requests that witness them.
- **Request-level verification.** Each anomalous request is attributed to its earliest and deepest anomalous
  service; counterfactual latency attribution and cross-modal corroboration complete the tests.
- **Risk-controlled decisions.** Selection with guaranteed risk accepts a diagnosis only when the selective error is
  certified below a target; otherwise a conformal candidate set is returned.
- **Evidence reports.** Markdown or JSON reports list local evidence, propagated symptoms with call paths, witness
  requests and verification outcomes.
- **Complete evaluation suite.** Eleven re-implemented baselines (including a dual-channel deep-learning causal
  model), ablations, sensitivity, robustness to missing modalities, trace sampling, alarm shifts and graph errors,
  selective prediction and faithfulness analyses.

## Installation

Clone the repository and install it in editable mode:

```bash
pip install -e .                    # core
pip install -e ".[baselines,plots]" # + PC-based baselines and figures
pip install -e ".[all]"             # + DC-Causal-RCA (PyTorch) and development tools
```

Python 3.9 or later is required.

## Quick start

A synthetic shop with six services and injected faults runs without any download:

```bash
evirca demo
```

```python
from evirca import EviRCA, evidence_report
from evirca.report import to_markdown
from evirca.synthetic import make_dataset

dataset = make_dataset(n_incidents=9)
incident = dataset.incident(dataset.ids()[0])
graph = dataset.graph(incident.system)

diagnosis = EviRCA().diagnose(incident, graph, dataset.reference_for(incident))
print(diagnosis.ranking[:3], diagnosis.indicators()[:2])
print(to_markdown(evidence_report(diagnosis, graph)))
```

Excerpt of a report:

```
**Diagnosis:** catalog (score 10.907; runner-up frontend, score 5.285)
**Inner-service indicator:** NetworkP90(ms)

| Local evidence                          | Modality | Type    | Strength | Onset (s)  |
| request_self_time                       | trace    | self    | 20.08    | [0.1, 5.1] |
| edge_network_gap (inventory - catalog)  | trace    | net     | 19.96    | [0.1, 5.1] |
| log_derived_gap (frontend - catalog)    | log      | net     | 20.0     | [0.1, 5.1] |

| Propagated symptom                      | Call path           | Admissible |
| frontend: request_latency               | frontend -> catalog | yes        |
```

## Using your own telemetry

EviRCA needs, per incident, any subset of

- spans: `trace, span, parent, svc, op, start, end`,
- logs: `t, svc, trace, span, level, key`,
- per-service metric tables with a `timestamp` column,

plus a fault-free reference (`Reference`) and a caller -> callee dependency graph. See
[docs/data_format.md](docs/data_format.md) and [examples/custom_telemetry.py](examples/custom_telemetry.py).

```python
from evirca import EviRCA, Incident, Reference
from evirca.reference import metric_null_distributions, window_stats
from evirca.telemetry import build_graph, prepare_spans

spans = prepare_spans(raw_spans, columns={"TraceID": "trace", "SpanID": "span", "ParentID": "parent",
                                          "Service": "svc", "Operation": "op", "Start": "start", "End": "end"})
incident = Incident(id="inc-42", alarm_time=t_alarm, spans=spans, logs=logs, metrics=metrics)
reference = Reference(normal={"spans": normal_spans, "logs": normal_logs},
                      corpus=[window_stats(lg, sp, lo, hi) for lg, sp, lo, hi in fault_free_windows],
                      metric_null=metric_null_distributions(metric_history, past_fault_times))
diagnosis = EviRCA().diagnose(incident, build_graph([normal_spans]), reference)
```

Accept or abstain with a risk guarantee once a few dozen labelled incidents are available:

```python
from evirca import SelectiveDiagnoser

selector = SelectiveDiagnoser(target_risk=0.10, delta=0.1).fit(past_diagnoses, past_roots)
selector.decide(diagnosis)   # {"confidence": ..., "accepted": True, "diagnosis": "payment"}
```

## Reproducing the results on Nezha

The evaluation uses the multimodal fault dataset released with Nezha (OnlineBoutique and TrainTicket, 101 incidents
with metrics, logs and traces).

```bash
git clone https://github.com/IntelligentDDS/Nezha.git
evirca prepare --data Nezha --cache cache/nezha --workers 2
evirca experiments --cache cache/nezha --out results          # about 20 minutes on two cores
evirca dc-causal --data Nezha --cache cache/nezha --out results   # optional, needs the neural extra
evirca figures --results results --out results/figures
```

or simply `bash experiments/reproduce.sh Nezha`. Details are in [docs/reproducing.md](docs/reproducing.md); the
tables obtained with the default configuration are in [results/reference](results/reference).

### Main results

Service-level accuracy (%) on the 101 incidents (OB: OnlineBoutique; TT-D1/TT-D2: the two TrainTicket collection
days). Nezha values are the official per-case results of its artifact.

| Method | OB AC@1 | TT-D1 AC@1 | TT-D2 AC@1 | All AC@1 | All AC@3 | All AC@5 | All MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| ε-Diagnosis | 41.1 | 3.6 | 5.9 | 24.8 | 43.6 | 52.5 | 0.388 |
| MicroRCA | 39.3 | 3.6 | 0.0 | 22.8 | 43.6 | 55.4 | 0.382 |
| CIRCA | 32.1 | 3.6 | 0.0 | 18.8 | 41.6 | 46.5 | 0.354 |
| MicroRank | 28.6 | 0.0 | 23.5 | 19.8 | 30.7 | 45.5 | 0.323 |
| PDiagnose | 30.4 | 7.1 | 5.9 | 19.8 | 42.6 | 57.4 | 0.373 |
| DC-Causal-RCA | 30.4 | 7.1 | 0.0 | 18.8 | 35.6 | 51.5 | 0.334 |
| Nezha | 92.9 | 89.3 | 82.4 | 90.1 | 97.0 | 97.0 | 0.932 |
| **EviRCA** | **96.4** | **89.3** | 64.7 | 89.1 | 96.0 | **98.0** | 0.927 |

Further results with the default configuration:

| Analysis | Result |
|---|---|
| Inner-service accuracy (AIS@1 / AIS@3, all incidents) | 78.2% / 89.1% |
| Traces removed from every incident (AC@1) | 76.2% (best baseline 24.8%) |
| 50% / 20% of traces sampled (AC@1) | 76.2% / 74.3% |
| Area under the risk-coverage curve (fused-score margin; oracle 0.007) | 0.021 |
| Selection with guaranteed risk, target 10% | 68.4% accepted, observed error 1.3% |
| Sufficiency / comprehensiveness of the cited evidence | 100% / 96% |
| Running time per incident (perception / reasoning, one core) | 0.25-1.3 s / about 1 ms |

## Baselines

| Family | Methods |
|---|---|
| Metric-based | NSigma, BARO, ε-Diagnosis |
| Graph and causal | MicroRCA, CIRCA, PC-PageRank, DC-Causal-RCA |
| Trace-based | MicroRank, TraceRCA |
| Multi-source | PDiagnose, MM-BARO |

All baselines share the interface `method(features, graph, entry) -> {service: score}` (see
`evirca/baselines`). DC-Causal-RCA is trained with incident-level cross-fitting so that no incident contributes
labels to its own diagnosis.

## Project layout

```
src/evirca/
  agents/        metric, log and trace agents; hypothesis agent; verifier; arbiter
  baselines/     re-implemented baselines and DC-Causal-RCA
  datasets/      in-memory datasets and the Nezha adapter
  experiments/   main results, ablations, sensitivity, robustness, selective prediction, figures
  evidence.py    evidence items and propagation semantics
  pipeline.py    EviRCA orchestration (perceive -> reason)
  selective.py   confidence functions, SGR and conformal sets
  report.py      evidence reports
  synthetic.py   request-level simulator for tests and examples
configs/         default configuration
docs/            method overview, data format, reproduction guide
examples/        quick start, custom telemetry, single Nezha incident
tests/           unit and end-to-end tests on synthetic data
```

## Configuration

`evirca config` prints all parameters; `configs/default.yaml` contains the defaults used in the experiments. Any
command that diagnoses incidents accepts `--config file.yaml`. In Python:

```python
from evirca import EviRCAConfig
cfg = EviRCAConfig().replace(hypothesis={"H": 60.0}, arbiter={"c_inst": 1.0})
```

## Testing

```bash
pip install -e ".[baselines,dev]"
pytest
ruff check src tests
```

## License

MIT, see [LICENSE](LICENSE).
