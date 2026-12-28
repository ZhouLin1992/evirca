"""Robustness to missing modalities, trace sampling, alarm misalignment and implausible distractor evidence."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import EviRCAConfig
from ..evidence import ORIGIN_TYPES, Evidence
from ..pipeline import EvidenceSet
from ..runner import baseline_ranks, reason_all
from .common import by_subset, cached_evidence, write

# tag -> (label, configuration change of the perception agents, degradation of the incident context)
VARIANTS = {
    "base": ("EviRCA (full)", {}, {}),
    "nocorpus": ("w/o historical window calibration", {"log": {"use_corpus": False}}, {}),
    "nometricnull": ("w/o empirical-null metric calibration", {"metric": {"mode": "simple"}}, {}),
    "drop_trace": ("traces unavailable", {}, {"drop": ("trace",)}),
    "drop_log": ("logs unavailable", {}, {"drop": ("log",)}),
    "drop_metric": ("metrics unavailable", {}, {"drop": ("metric",)}),
    "tracefrac50": ("50% traces sampled", {}, {"trace_frac": 0.5}),
    "tracefrac20": ("20% traces sampled", {}, {"trace_frac": 0.2}),
    "shift_m30": ("alarm time -30 s", {}, {"t0_shift": -30.0}),
    "shift_p30": ("alarm time +30 s", {}, {"t0_shift": 30.0}),
    "shift_p60": ("alarm time +60 s", {}, {"t0_shift": 60.0}),
}


def variant_evidence(dataset, out_dir, tag: str, log=None) -> dict:
    label, change, degradations = VARIANTS[tag]
    cfg = EviRCAConfig().replace(**change) if change else None
    return cached_evidence(dataset, out_dir, tag, config=cfg, degradations=degradations, log=log)


def robustness_table(dataset, out_dir, tags=None, log=None) -> pd.DataFrame:
    rows = []
    for tag in tags or VARIANTS:
        evsets = variant_evidence(dataset, out_dir, tag, log)
        for temporal in (True, False):
            df = reason_all(dataset, evsets, EviRCAConfig().replace(hypothesis={"temporal": temporal}))
            for r in by_subset(df, VARIANTS[tag][0]):
                rows.append({**r, "tag": tag, "temporal": temporal})
    return pd.DataFrame(rows)


def with_distractor(evset: EvidenceSet, root: str, graph, delay: float, rng) -> EvidenceSet:
    """Add a strong origin anomaly at a random non-root service that starts ``delay`` seconds after the incident."""
    ev = list(evset.evidence)
    his = [e.hi for e in ev if e.etype != "traffic"]
    onset = float(np.quantile(his, 0.1)) if his else 0.0
    root_loc = [e.strength for e in ev if (e.svc == root or e.peer == root) and e.etype in ORIGIN_TYPES]
    strength = max(root_loc) if root_loc else 15.0
    cands = [s for s in evset.services if s != root and s in graph]
    s = cands[rng.integers(len(cands))]
    for k, (mod, typ, feat) in enumerate([("metric", "resource", "CpuUsageRate(%)"),
                                          ("trace", "self", "request_self_time")]):
        ev.append(Evidence(s, mod, typ, feat, strength, onset + delay, onset + delay + 5.0, 1e-6, eid=10000 + k,
                           detail={"injected": True}))
    return EvidenceSet(evset.incident_id, ev, evset.services, evset.tested_edges, evset.verifier_state,
                       evset.seconds)


def distractor_table(dataset, evsets, delays=(30.0, 60.0), seeds=range(5)) -> pd.DataFrame:
    rows = []
    for delay in delays:
        for seed in seeds:
            rng = np.random.default_rng(seed)
            ev2 = {}
            for cid, es in evsets.items():
                m = dataset.meta(cid)
                ev2[cid] = with_distractor(es, m.root, dataset.graph(m.system), delay, rng)
            for temporal in (True, False):
                df = reason_all(dataset, ev2, EviRCAConfig().replace(hypothesis={"temporal": temporal}))
                for r in by_subset(df, f"delay{delay}"):
                    rows.append({**r, "delay": delay, "seed": seed, "temporal": temporal})
    return pd.DataFrame(rows)


def baselines_without_traces(dataset) -> pd.DataFrame:
    """Accuracy of the re-implemented baselines when the traces of every incident are removed."""
    bl = baseline_ranks(dataset, degradations={"drop": ("trace",)})
    rows = []
    for m, x in bl.groupby("method", sort=False):
        rows += by_subset(x, m, key="method")
    return pd.DataFrame(rows)


def run(dataset, out_dir, log=print) -> dict:
    out = Path(out_dir)
    tables = {"robustness.csv": robustness_table(dataset, out, log=log),
              "distractor.csv": distractor_table(dataset, cached_evidence(dataset, out, "base", log=log)),
              "baselines_without_traces.csv": baselines_without_traces(dataset)}
    for name, df in tables.items():
        write(df, out, name, log)
    return tables
