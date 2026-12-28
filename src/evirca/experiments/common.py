"""Shared helpers of the experiment suite."""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from ..evaluation import summarize
from ..runner import load_evidence, perceive_all, save_evidence

SUBSETS = ("OB", "TT-D1", "TT-D2", "ALL")
METRIC_COLUMNS = ("AC@1", "AC@3", "AC@5", "Avg@5", "MRR")


def by_subset(df: pd.DataFrame, label: str, rank_col: str = "rank", key: str = "variant") -> list:
    """Accuracy per evaluation subset and overall."""
    rows = []
    for g, x in list(df.groupby("subset")) + [("ALL", df)]:
        rows.append({key: label, "subset": g, **summarize(x[rank_col])})
    return rows


def evidence_path(out_dir, tag: str = "base") -> Path:
    return Path(out_dir) / "cache" / f"evidence_{tag}.pkl.gz"


def cached_evidence(dataset, out_dir, tag: str = "base", config=None, degradations=None, log=None) -> dict:
    """Perception results for one variant, computed once and cached under ``<out>/cache``."""
    path = evidence_path(out_dir, tag)
    if path.exists():
        return load_evidence(path)
    t = time.time()
    ev = perceive_all(dataset, config=config, degradations=degradations)
    save_evidence(ev, path)
    if log:
        log(f"perception [{tag}]: {len(ev)} incidents in {time.time() - t:.0f} s")
    return ev


def write(df: pd.DataFrame, out_dir, name: str, log=None) -> Path:
    path = Path(out_dir) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    if log:
        log(f"wrote {path}")
    return path
