# Method overview

EviRCA localises the root-cause service of an incident and an indicator inside it (resource type, network delay
or code region), and returns the evidence that supports the decision. It is organised as a set of agents that
communicate only through typed evidence items and test results.

![Architecture](figures/architecture.png)

## Evidence items

Every finding is an `Evidence` record (`evirca/evidence.py`):

| field | meaning |
|-------|---------|
| `svc`, `peer` | service, and the other endpoint for edge evidence |
| `modality` | `metric`, `log` or `trace` |
| `etype` | `resource`, `self`, `net`, `transition` (origin types); `latency`, `error`, `missing`, `flow`, `traffic` (symptom types) |
| `feature` | metric name, statement, or derived feature such as `request_self_time` |
| `strength` | calibrated effect size; the weight is `1 - exp(-strength / 8)` |
| `lo`, `hi` | onset interval relative to the alarm time (s) |
| `witnesses` | requests (trace ids) in which the anomaly is observed, with the time of its first occurrence |

## Perception agents (`evirca/agents/`)

* **Metric agent**: compares the samples after the alarm with the median of the samples before it; the statistic is
  standardised against an empirical null obtained at fault-free anchor times of the same day, and the
  Benjamini-Hochberg procedure controls the false discovery rate over all metric tests of the incident.
* **Log agent**: quasi-Poisson tests for error bursts, quasi-binomial tests for statement-share changes, and
  binomial tests for broken code-path transitions within span-local event sequences. Every candidate must also be
  rare in a corpus of fault-free windows. Logs that carry trace identifiers additionally yield inter-service
  timing between adjacent services.
* **Trace agent**: server self time (excluding the time spent waiting for outgoing calls), request latency and
  caller-callee edge gaps, standardised per operation against the pre-alarm baseline and tested with
  Mann-Whitney tests; onsets are estimated on 5 s bins.

## Reasoning

* **Hypothesis agent**: scores every service as the single root cause. Each evidence type has propagation
  semantics: origin types are explained only by a fault at the evidence service (or an endpoint of the edge),
  symptom types propagate from callees to callers along the dependency graph. A propagated explanation must be
  temporally admissible (the symptom cannot start before the root and must start within a horizon) and is
  credited in proportion to the requests in which the root shows an earlier anomaly. Scores are log-likelihood
  ratios against a background explanation.
* **Verifier agent**: attributes each anomalous request to its origin service (an anomalous service without an
  anomalous descendant in the same request, earliest first) and runs temporal-precedence, co-occurrence,
  counterfactual-latency and cross-modal corroboration tests for the top hypotheses.
* **Arbiter**: fuses graph-level scores with request-level votes, ranks the candidates, selects the inner-service
  indicator by fault-signature parsimony and writes the evidence report.

## Selective prediction (`evirca/selective.py`)

`SelectiveDiagnoser` accepts a diagnosis when its confidence exceeds a threshold chosen on calibration incidents by
selection with guaranteed risk, so that the error among accepted diagnoses stays below a target with high
probability. Rejected diagnoses come with a split-conformal candidate set. The confidence functions are the
fused-score margin (default), the normalised top score and a verification-modulated confidence; the experiment suite
additionally evaluates a logistic model on evidence features fitted on calibration folds.

## Configuration

All thresholds and weights are fields of `EviRCAConfig` (`evirca/config.py`); `configs/default.yaml` lists the
defaults. Ablations are configuration changes, for example
`EviRCAConfig().replace(hypothesis={"temporal": False})`.
