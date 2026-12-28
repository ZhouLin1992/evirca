"""Selective prediction: confidence functions, AURC, selection with guaranteed risk and conformal candidate sets.

Confidence functions: ``margin`` and ``top_score`` use the fused scores only; ``evidence`` modulates the score by
the verification support of the top hypothesis (fixed, label-free); ``learned`` is a logistic regression on the
evidence features, fitted on the calibration folds only.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from ..runner import reason_all
from ..selective import FEATURES, aurc, confidence_features, conformal_rank_sets, conformal_sets, sgr_threshold
from .common import cached_evidence, write


def evaluate(scores: list, hypotheses: list, roots: list, correct, repeats: int = 100, folds: int = 5,
             target_risks=(0.05, 0.10, 0.15), delta: float = 0.1, alphas=(0.05, 0.10, 0.20), seed: int = 0):
    """Repeated K-fold evaluation. Returns (features, AURC table, SGR table, conformal table)."""
    X = pd.DataFrame([confidence_features(F, H) for F, H in zip(scores, hypotheses)])
    y = np.asarray(correct, bool)
    rng = np.random.default_rng(seed)
    n = len(y)
    aur = {k: [] for k in ("margin", "top_score", "evidence", "learned", "oracle", "random")}
    sel, conf_rows = [], []
    for rep in range(repeats):
        parts = np.array_split(rng.permutation(n), folds)
        test_conf = {k: np.zeros(n) for k in ("margin", "top_score", "evidence", "learned")}
        for f in range(folds):
            test = parts[f]
            cal = np.concatenate([parts[j] for j in range(folds) if j != f])
            lr = LogisticRegression(C=1.0, max_iter=2000).fit(X.iloc[cal][list(FEATURES)].values, y[cal])
            confs = {"margin": X["margin"].values, "top_score": X["top_score"].values,
                     "evidence": X["evidence"].values, "learned": lr.predict_proba(X[list(FEATURES)].values)[:, 1]}
            for name, c in confs.items():
                test_conf[name][test] = c[test]
                if name in ("margin", "evidence", "learned"):
                    for r_star in target_risks:
                        th = sgr_threshold(c[cal], y[cal], r_star, delta)
                        acc = c[test] >= th
                        sel.append({"rep": rep, "conf": name, "r_star": r_star, "n_acc": int(acc.sum()),
                                    "n_err": int((~y[test][acc]).sum()), "n": len(test)})
            Fc, rc = [scores[i] for i in cal], [roots[i] for i in cal]
            Ft, rt = [scores[i] for i in test], [roots[i] for i in test]
            for alpha in alphas:
                for kind, fn in (("gap", conformal_sets), ("rank", conformal_rank_sets)):
                    S = fn(Fc, rc, Ft, alpha)
                    conf_rows.append({"rep": rep, "alpha": alpha, "kind": kind,
                                      "hit": sum(r in s for r, s in zip(rt, S)), "size": sum(len(s) for s in S),
                                      "n": len(test)})
        for name, c in test_conf.items():
            aur[name].append(aurc(c, y))
        aur["oracle"].append(aurc(y.astype(float), y))
        aur["random"].append(aurc(rng.random(n), y))
    sel = pd.DataFrame(sel).groupby(["rep", "conf", "r_star"])[["n_acc", "n_err", "n"]].sum().reset_index()
    sel["coverage"] = sel.n_acc / sel.n
    sel["risk"] = np.where(sel.n_acc > 0, sel.n_err / sel.n_acc.clip(lower=1), 0.0)
    sel["violation"] = sel.risk > sel.r_star
    cr = pd.DataFrame(conf_rows).groupby(["rep", "alpha", "kind"])[["hit", "size", "n"]].sum().reset_index()
    cr["coverage"] = cr.hit / cr.n
    cr["avg_size"] = cr["size"] / cr.n
    aur = pd.DataFrame([{"confidence": k, "aurc_mean": float(np.mean(v)), "aurc_std": float(np.std(v))}
                        for k, v in aur.items()])
    return X, aur, sel, cr


def run(dataset, out_dir, log=print, repeats: int = 100) -> dict:
    out = Path(out_dir)
    evsets = cached_evidence(dataset, out, "base", log=log)
    df = reason_all(dataset, evsets, keep_diagnoses=True)
    diags = list(df["diagnosis"])
    X, aur, sel, cr = evaluate([d.scores for d in diags], [d.hypotheses for d in diags], list(df["root"]),
                               df["rank"].values == 1, repeats=repeats)
    tables = {"confidence_features.csv": X.assign(id=df["id"].values, correct=df["rank"].values == 1),
              "selective_aurc.csv": aur, "selective_sgr.csv": sel, "selective_conformal.csv": cr}
    for name, t in tables.items():
        write(t, out, name, log)
    return tables
