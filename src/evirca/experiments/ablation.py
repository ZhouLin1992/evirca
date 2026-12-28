"""Reasoning ablations, hyper-parameter sensitivity and robustness to dependency-graph errors.

All variants re-score the cached evidence of the base perception run, so they isolate the reasoning stage.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import EviRCAConfig
from ..runner import reason_all
from .common import by_subset, cached_evidence, write

ABLATIONS = [
    ("w/o typed propagation", {"hypothesis": {"typed": False}}, None),
    ("w/o temporal constraints", {"hypothesis": {"temporal": False}}, None),
    ("w/o trace-linked verification", {"hypothesis": {"instance": False}}, None),
    ("w/o request-level origin evidence", {"arbiter": {"use_instance": False}}, None),
    ("w/o edge consistency", {"hypothesis": {"edge_consistency": False}}, None),
    ("w/o symptom explanation (local only)", {"hypothesis": {"w_sym": 0.0}}, None),
    ("w/o evidence grouping", {"hypothesis": {"group": False}}, None),
    ("w/o log-derived timing", {}, lambda e: e.feature != "log_derived_gap"),
]
MODALITY_SUBSETS = [(("metric",), "metrics only"), (("log",), "logs only"), (("trace",), "traces only"),
                    (("metric", "log"), "metrics+logs"), (("metric", "trace"), "metrics+traces"),
                    (("log", "trace"), "logs+traces")]
SENSITIVITY = {
    "hypothesis": {"eps0": [0.01, 0.02, 0.05, 0.1, 0.2], "gamma": [0.7, 0.8, 0.9, 0.95, 1.0],
                   "H": [15.0, 30.0, 60.0, 120.0, 1e9], "tol": [0.0, 5.0, 10.0, 20.0, 40.0],
                   "w_sym": [0.0, 0.25, 0.5, 0.75, 1.0], "tol_origin": [0.0, 5.0, 10.0, 20.0, 1e9],
                   "inst_floor": [0.0, 0.05, 0.1, 0.3, 1.0]},
    "arbiter": {"c_inst": [0.0, 0.5, 1.0, 2.0, 3.0, 5.0], "n0": [5.0, 10.0, 20.0, 40.0, 80.0]},
}


def ablation_table(dataset, evsets, base: EviRCAConfig | None = None) -> pd.DataFrame:
    base = base or EviRCAConfig()
    rows = by_subset(reason_all(dataset, evsets, base), "EviRCA (full)")
    for label, change, filt in ABLATIONS:
        rows += by_subset(reason_all(dataset, evsets, base.replace(**change), evidence_filter=filt), label)
    for mods, label in MODALITY_SUBSETS:
        cfg = base.replace(arbiter={"use_instance": "log" in mods})
        rows += by_subset(reason_all(dataset, evsets, cfg, evidence_filter=lambda e, mods=mods: e.modality in mods),
                          f"evidence: {label}")
    return pd.DataFrame(rows)


def sensitivity_table(dataset, evsets, base: EviRCAConfig | None = None) -> pd.DataFrame:
    base = base or EviRCAConfig()
    rows = []
    for section, grid in SENSITIVITY.items():
        for param, values in grid.items():
            for v in values:
                df = reason_all(dataset, evsets, base.replace(**{section: {param: v}}))
                for r in by_subset(df, f"{param}={v}"):
                    rows.append({**r, "param": param, "value": v})
    return pd.DataFrame(rows)


def perturb_graph(G, mode: str, frac: float, rng):
    H = G.copy()
    E, nodes = list(H.edges()), list(H.nodes())
    if mode == "drop":
        for i in rng.choice(len(E), int(frac * len(E)), replace=False):
            H.remove_edge(*E[i])
    else:
        n_add, added = int(frac * len(E)), 0
        while added < n_add:
            u, v = rng.choice(nodes, 2, replace=False)
            if not H.has_edge(u, v):
                H.add_edge(u, v)
                added += 1
    return H


def graph_perturbation_table(dataset, evsets, base: EviRCAConfig | None = None, fractions=(0.1, 0.2, 0.3, 0.5),
                             seeds=range(5)) -> pd.DataFrame:
    """Accuracy when a fraction of the dependency edges is removed or spurious edges are added."""
    rows = []
    for mode in ("drop", "add"):
        for frac in fractions:
            for seed in seeds:
                rng = np.random.default_rng(seed)
                graphs = {k: perturb_graph(G, mode, frac, rng) for k, G in dataset.graphs.items()}
                df = reason_all(dataset, evsets, base, graphs=graphs)
                for r in by_subset(df, f"{mode}{frac}"):
                    rows.append({**r, "mode": mode, "frac": frac, "seed": seed})
    return pd.DataFrame(rows)


def run(dataset, out_dir, log=print) -> dict:
    out = Path(out_dir)
    evsets = cached_evidence(dataset, out, "base", log=log)
    tables = {"ablation_reasoning.csv": ablation_table(dataset, evsets),
              "sensitivity.csv": sensitivity_table(dataset, evsets),
              "graph_perturbation.csv": graph_perturbation_table(dataset, evsets)}
    for name, df in tables.items():
        write(df, out, name, log)
    return tables
