"""Main results: EviRCA and baseline ranks, accuracy tables, per-fault-type accuracy and significance tests."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..evaluation import bootstrap_ci, mcnemar_exact, summarize, wilcoxon_reciprocal_rank
from ..runner import add_indicator_hits, baseline_ranks, reason_all
from .common import by_subset, cached_evidence, write


def evirca_ranks(dataset, evsets: dict, config=None) -> pd.DataFrame:
    """Per-incident ranks and inner-service hits of EviRCA, joined with Nezha's official ranks when available."""
    df = add_indicator_hits(reason_all(dataset, evsets, config, keep_diagnoses=True), dataset)
    df = df.drop(columns=["diagnosis"])
    for level, col in (("service", "rank_nezha"), ("inner", "rank_nezha_inner")):
        off = dataset.official_ranks(level) if hasattr(dataset, "official_ranks") else None
        if off is not None:
            df = df.merge(off[["id", "rank"]].rename(columns={"rank": col}), on="id", how="left")
    return df


def comparison_table(ev: pd.DataFrame, bl: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method, x in bl.groupby("method", sort=False):
        rows += by_subset(x, method, key="method")
    if "rank_nezha" in ev:
        rows += by_subset(ev.dropna(subset=["rank_nezha"]), "Nezha", "rank_nezha", key="method")
    rows += by_subset(ev, "EviRCA", key="method")
    return pd.DataFrame(rows)


def inner_service_table(ev: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for g, x in list(ev.groupby("subset")) + [("ALL", ev)]:
        r = {"subset": g, "n": len(x), **{f"EviRCA AIS@{k}": float(x[f"ais{k}"].mean()) for k in (1, 3, 5)}}
        if "rank_nezha_inner" in x:
            for k in (1, 3, 5):
                r[f"Nezha AIS@{k}"] = float((x.rank_nezha_inner <= k).mean())
        rows.append(r)
    return pd.DataFrame(rows)


def per_type_table(ev: pd.DataFrame, bl: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (g, ft), x in ev.groupby(["subset", "ftype"]):
        r = {"subset": g, "ftype": ft, "n": len(x), "EviRCA": float((x["rank"] <= 1).mean())}
        if "rank_nezha" in x:
            r["Nezha"] = float((x.rank_nezha <= 1).mean())
        for m, y in bl[bl.id.isin(x.id)].groupby("method", sort=False):
            r[m] = float((y["rank"] <= 1).mean())
        rows.append(r)
    return pd.DataFrame(rows)


def significance_table(ev: pd.DataFrame, bl: pd.DataFrame) -> pd.DataFrame:
    rows = []
    others = [(m, x.set_index("id").loc[ev.id, "rank"].values) for m, x in bl.groupby("method", sort=False)]
    if "rank_nezha" in ev:
        others.append(("Nezha", ev.rank_nezha.values))
    mine = ev["rank"].values
    for m, other in others:
        a_only, b_only, p = mcnemar_exact(mine <= 1, other <= 1)
        rows.append({"vs": m, "n": len(mine), "EviRCA_only": a_only, "other_only": b_only, "mcnemar_p": p,
                     "wilcoxon_p": wilcoxon_reciprocal_rank(mine, other)})
    return pd.DataFrame(rows)


def confidence_intervals(ev: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for g, x in list(ev.groupby("subset")) + [("ALL", ev)]:
        m, lo, hi = bootstrap_ci((x["rank"].values <= 1).astype(float))
        rows.append({"subset": g, "AC@1": m, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def run(dataset, out_dir, with_baselines: bool = True, log=print) -> dict:
    """Compute and write all main-result tables under ``out_dir``."""
    out = Path(out_dir)
    evsets = cached_evidence(dataset, out, "base", log=log)
    ev = evirca_ranks(dataset, evsets)
    write(ev, out, "evirca_ranks.csv", log)
    bl_path = out / "baselines_ranks.csv"
    if with_baselines or not bl_path.exists():
        bl = baseline_ranks(dataset)
        write(bl, out, "baselines_ranks.csv", log)
    bl = pd.read_csv(bl_path)
    dc_path = out / "dc_causal_ranks.csv"
    if dc_path.exists():
        dc = pd.read_csv(dc_path)
        dc = dc.groupby("id", as_index=False)["rank"].median().merge(ev[["id", "system", "subset", "ftype", "root"]],
                                                                       on="id")
        dc["method"] = "DC-Causal-RCA"
        bl = pd.concat([bl, dc[bl.columns.intersection(dc.columns)]], ignore_index=True)
    tables = {"main_table.csv": comparison_table(ev, bl), "inner_service.csv": inner_service_table(ev),
              "per_type.csv": per_type_table(ev, bl), "significance.csv": significance_table(ev, bl),
              "ac1_ci.csv": confidence_intervals(ev)}
    for name, df in tables.items():
        write(df, out, name, log)
    s = summarize(ev["rank"])
    log(f"EviRCA: AC@1 {s['AC@1']:.3f}  AC@3 {s['AC@3']:.3f}  AC@5 {s['AC@5']:.3f}  MRR {s['MRR']:.3f}")
    return {"evirca": ev, "baselines": bl, **tables}


def efficiency_table(evsets: dict, dataset, config=None) -> pd.DataFrame:
    """Perception time (measured when the evidence was computed) and reasoning time per incident."""
    import time

    from ..pipeline import EviRCA
    rca = EviRCA(config)
    rows = []
    for cid, es in evsets.items():
        m = dataset.meta(cid)
        t = time.time()
        rca.reason(es, dataset.graph(m.system))
        rows.append({"id": cid, "system": m.system, "perception_s": es.seconds, "reasoning_s": time.time() - t,
                     "n_evidence": len(es.evidence)})
    return pd.DataFrame(rows)

