"""Batch execution over a prepared dataset: perception, cached re-scoring and evaluation tables."""
from __future__ import annotations

import gzip
import pickle
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from .config import EviRCAConfig
from .evaluation import rank_with_ties, summarize
from .indicators import indicator_hit
from .pipeline import EviRCA

SUBSETS = ("OB", "TT-D1", "TT-D2")


def _ids(dataset, systems=None) -> list:
    return dataset.ids(systems) if systems is not None else dataset.ids()


def perceive_all(dataset, config: EviRCAConfig | None = None, systems=None, degradations: dict | None = None,
                 log=None) -> dict:
    """Run the perception stage for every incident. ``degradations`` is passed to the incident context
    (``drop``, ``trace_frac``, ``t0_shift``); trace sampling uses a per-incident seed derived from its id."""
    rca = EviRCA(config)
    out = {}
    for cid in _ids(dataset, systems):
        inc = dataset.incident(cid)
        kw = dict(degradations or {})
        if kw.get("trace_frac", 1.0) < 1.0:
            kw["rng"] = np.random.default_rng(zlib.crc32(cid.encode()))
        ctx = rca.context(inc, dataset.graph(inc.system), dataset.reference_for(inc), **kw)
        out[cid] = rca.perceive(ctx)
        if log:
            log(f"{cid}: {len(out[cid].evidence)} evidence items in {out[cid].seconds:.2f} s")
    return out


def save_evidence(evsets: dict, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as fh:
        pickle.dump(evsets, fh)


def load_evidence(path) -> dict:
    with gzip.open(path, "rb") as fh:
        return pickle.load(fh)


def reason_all(dataset, evsets: dict, config: EviRCAConfig | None = None, graphs: dict | None = None,
               evidence_filter=None, keep_diagnoses: bool = False) -> pd.DataFrame:
    """Re-score cached evidence; returns one row per incident with the rank of the true root cause."""
    rca = EviRCA(config)
    rows = []
    for cid, evset in evsets.items():
        m = dataset.meta(cid)
        G = (graphs or dataset.graphs)[m.system]
        d = rca.reason(evset, G, evidence_filter)
        row = {"id": cid, "system": m.system, "subset": dataset.subset(cid), "ftype": m.ftype, "root": m.root,
               "rank": d.rank_of(m.root), "top": d.top}
        if keep_diagnoses:
            row["diagnosis"] = d
        rows.append(row)
    return pd.DataFrame(rows)


def add_indicator_hits(df: pd.DataFrame, dataset, ks=(1, 3, 5)) -> pd.DataFrame:
    hits = {k: [] for k in ks}
    for _, r in df.iterrows():
        m = dataset.meta(r["id"])
        pairs = r["diagnosis"].indicators()
        for k in ks:
            hits[k].append(indicator_hit(pairs, m.root, m.indicator if isinstance(m.indicator, str) else "", k))
    for k in ks:
        df[f"ais{k}"] = hits[k]
    return df


def summary_table(df: pd.DataFrame, rank_col: str = "rank", label: str | None = None) -> pd.DataFrame:
    rows = []
    for g, x in list(df.groupby("subset")) + [("ALL", df)]:
        rows.append({"method": label, "subset": g, **summarize(x[rank_col])})
    return pd.DataFrame(rows)


def baseline_ranks(dataset, methods=None, systems=None, entries: dict | None = None, seed: int = 0,
                   degradations: dict | None = None, log=None) -> pd.DataFrame:
    """Ranks of the true root cause for the re-implemented baselines.

    Services without a score are ranked last; ties are broken with one generator shared by all incidents
    (processed in dataset order), which makes the table reproducible.
    """
    import time

    from .baselines import BASELINES, run_baselines
    from .data import IncidentContext
    methods = list(methods or BASELINES)
    rng = np.random.default_rng(seed)
    rows = []
    for cid in _ids(dataset, systems):
        inc = dataset.incident(cid)
        m = dataset.meta(cid)
        kw = dict(degradations or {})
        if kw.get("trace_frac", 1.0) < 1.0:
            kw["rng"] = np.random.default_rng(zlib.crc32(cid.encode()))
        ctx = IncidentContext(inc, dataset.graph(inc.system), dataset.reference_for(inc), **kw)
        entry = (entries or {}).get(inc.system) or getattr(dataset, "entry", lambda s: None)(inc.system)
        t = time.time()
        res = run_baselines(ctx, dataset.graph(inc.system), entry, methods)
        sec = (time.time() - t) / max(len(methods), 1)
        for name in methods:
            rows.append({"id": cid, "system": m.system, "subset": dataset.subset(cid), "ftype": m.ftype,
                         "root": m.root, "method": name,
                         "rank": rank_with_ties(res[name], m.root, ctx.services, rng), "seconds": sec})
        if log:
            log(f"{cid}: baselines done")
    return pd.DataFrame(rows)
