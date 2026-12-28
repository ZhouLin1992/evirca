"""Configuration of the EviRCA agents. Defaults are the values used in the paper for all systems."""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path

from .reference import DEFAULT_METRIC_TYPES


@dataclass
class MetricAgentConfig:
    fdr: float = 0.01                 # Benjamini-Hochberg level over all metric tests of an incident
    n_pre: int = 3                    # samples before the alarm (median baseline)
    n_post: int = 2                   # samples after the alarm
    min_null: int = 50                # minimum size of a null distribution
    mode: str = "null"                # "null" (calibrated) or "simple" (robust z-score, ablation)
    z_simple: float = 4.0
    metric_types: dict = field(default_factory=lambda: dict(DEFAULT_METRIC_TYPES))


@dataclass
class LogAgentConfig:
    z: float = 4.0                    # threshold of the share and error tests
    p_transition: float = 1e-4        # binomial test of broken transitions
    p_hist: float = 0.2               # historical tail probability against the reference corpus
    min_count: int = 10
    use_corpus: bool = True
    min_trace_coverage: float = 0.9   # use span-local sequences only if traces cover the logged requests
    gap_min_effect: float = 1.0       # log-derived inter-service gaps
    gap_max_p: float = 1e-3


@dataclass
class TraceAgentConfig:
    min_effect: float = 0.6           # mean shift of standardised values
    max_p: float = 1e-3               # one-sided Mann-Whitney test
    u_max: float = 10.0
    witness_threshold: float = 2.0


@dataclass
class HypothesisConfig:
    eps0: float = 0.05                # background rate of unexplained evidence
    gamma: float = 0.95               # path decay
    H: float = 120.0                  # propagation horizon (s)
    tol: float = 10.0                 # temporal tolerance (s)
    kappa: float = 0.1                # penalty of temporally inadmissible explanations
    silent: float = 0.1               # penalty of candidates without local evidence
    w_sym: float = 0.5                # weight of symptom (non-origin) evidence
    tol_origin: float = 5.0           # late-origin tolerance (s)
    kappa_late: float = 0.3
    inst_floor: float = 0.1           # rho in the trace-linked verification factor
    inst_tol: float = 0.02            # delta (s)
    typed: bool = True
    temporal: bool = True
    group: bool = True
    edge_consistency: bool = True
    instance: bool = True
    inst_time: bool = True
    reliability: dict = field(default_factory=lambda: {"log_derived_gap": 0.6})


@dataclass
class VerifierConfig:
    u_threshold: float = 3.0


@dataclass
class ArbiterConfig:
    c_inst: float = 2.0               # weight of request-level origin votes
    n0: float = 20.0                  # saturation of the vote term
    eps0: float = 0.05
    origin_tol: float = 0.0
    top_k: int = 5                    # hypotheses passed to the verifier
    use_instance: bool = True
    use_verifier: bool = True


@dataclass
class EviRCAConfig:
    metric: MetricAgentConfig = field(default_factory=MetricAgentConfig)
    log: LogAgentConfig = field(default_factory=LogAgentConfig)
    trace: TraceAgentConfig = field(default_factory=TraceAgentConfig)
    hypothesis: HypothesisConfig = field(default_factory=HypothesisConfig)
    verifier: VerifierConfig = field(default_factory=VerifierConfig)
    arbiter: ArbiterConfig = field(default_factory=ArbiterConfig)
    agents: tuple = ("metric", "trace", "log")

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> EviRCAConfig:
        kinds = {"metric": MetricAgentConfig, "log": LogAgentConfig, "trace": TraceAgentConfig,
                 "hypothesis": HypothesisConfig, "verifier": VerifierConfig, "arbiter": ArbiterConfig}
        kw = {}
        for k, v in (d or {}).items():
            if k in kinds:
                base = dataclasses.asdict(kinds[k]())
                base.update(v or {})
                if k == "metric" and "metric_types" in base:
                    base["metric_types"] = {m: tuple(t) for m, t in base["metric_types"].items()}
                kw[k] = kinds[k](**base)
            elif k == "agents":
                kw[k] = tuple(v)
            else:
                raise KeyError(f"unknown configuration section: {k}")
        return cls(**kw)

    @classmethod
    def load(cls, path) -> EviRCAConfig:
        path = Path(path)
        text = path.read_text()
        if path.suffix in (".yaml", ".yml"):
            import yaml
            return cls.from_dict(yaml.safe_load(text))
        return cls.from_dict(json.loads(text))

    def replace(self, **sections) -> EviRCAConfig:
        """Copy with selected fields changed, e.g. ``cfg.replace(hypothesis={"temporal": False})``."""
        d = self.to_dict()
        for k, v in sections.items():
            if isinstance(v, dict):
                d[k].update(v)
            else:
                d[k] = v
        return EviRCAConfig.from_dict(d)
