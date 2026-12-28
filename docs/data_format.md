# Data format

EviRCA works on three kinds of telemetry per incident. Every modality is optional; the agents use whatever is
available.

## Incident

```python
from evirca import Incident

incident = Incident(
    id="checkout-2026-03-01T10:42",
    alarm_time=1772361720.0,      # seconds since the epoch
    spans=spans,                  # DataFrame prepared with evirca.telemetry.prepare_spans, or None
    logs=logs,                    # DataFrame with the log columns below, or None
    metrics=metrics,              # {service: DataFrame with a "timestamp" column}, or None
    system="shop",                # deployment name, used to look up the graph and reference
    root_cause="payment",         # ground truth, only needed for evaluation
    fault_type="cpu_contention",
)
```

Spans and logs should cover a few minutes around the alarm (the analysis window is five minutes on each side by
default; one to two minutes before the alarm are enough).

### Spans

| column   | meaning                                         |
|----------|-------------------------------------------------|
| `trace`  | trace identifier                                |
| `span`   | span identifier                                 |
| `parent` | parent span identifier (any unknown id for root spans) |
| `svc`    | service that emitted the span                   |
| `op`     | operation name                                  |
| `start`  | start time (s)                                  |
| `end`    | end time (s)                                    |

`prepare_spans(df, columns={...})` renames source columns, and derives the duration, the parent service and
operation, the exclusive (self) time and the span kind.

### Logs

| column  | meaning                                                                  |
|---------|--------------------------------------------------------------------------|
| `t`     | timestamp (s)                                                            |
| `svc`   | service                                                                  |
| `trace` | trace identifier of the request, if logged                               |
| `span`  | span identifier, if logged                                               |
| `level` | `INFO`, `WARN` or `ERROR`                                                |
| `key`   | statement identifier: a logger name with line number or a masked template |

Trace and span identifiers enable the code-path transition test and the log-derived timing between services.
Without them the log agent still tests error bursts and statement shares.

### Metrics

One table per service with a `timestamp` column (seconds) and one column per metric at a regular interval (one
minute in Nezha). `evirca.reference.DEFAULT_METRIC_TYPES` maps metric names to an evidence type (`resource`,
`latency`, `error`, `traffic`) and a direction; pass your own mapping through `MetricAgentConfig.metric_types`.

## Reference statistics

`Reference` holds what the agents calibrate against:

* `normal`: a fault-free window `{"spans": ..., "logs": ...}` used for the code-path transition test;
* `corpus`: statistics of fault-free windows (`evirca.reference.window_stats`), used to calibrate log tests
  against the historical variability of each statement;
* `metric_null`: empirical null distributions of the metric deviation statistic
  (`evirca.reference.metric_null_distributions` on a long metric history, e.g. one day).

The pre-alarm part of past incidents is a convenient source of fault-free windows.

## Dependency graph

A `networkx.DiGraph` with an edge `caller -> callee` for every observed call. `evirca.telemetry.build_graph`
builds it from span tables.

## Datasets

`evirca.datasets.IncidentDataset(incidents, graphs, references, entries)` bundles incidents for batch runs and for
the experiment suite. `evirca.datasets.NezhaDataset` converts the Nezha release into a cache that
`evirca.datasets.PreparedNezha` loads.
