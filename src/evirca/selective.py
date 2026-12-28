"""Low-confidence rejection: confidence estimates, selection with guaranteed risk and conformal candidate sets."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

FEATURES = ("top_score", "margin", "support", "inst_share", "coverage", "temporal", "corrob", "n_local")


def confidence_features(scores: dict, hypotheses: dict) -> dict:
    """Confidence features of a diagnosis; ``evidence`` is the evidence-grounded confidence used for abstention."""
    order = sorted(scores, key=lambda s: -scores[s])
    s1 = order[0]
    s2 = order[1] if len(order) > 1 else order[0]
    f1, f2 = scores[s1], scores[s2]
    h = hypotheses[s1]
    v = h.get("verification", {})
    vs = [v.get("temporal", 1.0), v.get("corroboration", 0.0)]
    if "counterfactual" in v or "cooccur" in v:
        vs.append(max(v.get("counterfactual", 0.0), v.get("cooccur", 0.0)))
    support = float(np.mean(vs))
    inst = h.get("instance_share", 0.0)
    top = f1 / (abs(f1) + 10.0)
    return {"margin": (f1 - f2) / (abs(f1) + 1.0), "top_score": top, "support": support, "inst_share": inst,
            "coverage": h.get("coverage", 0.0), "temporal": v.get("temporal", 1.0),
            "corrob": v.get("corroboration", 0.0), "n_local": math.log1p(h.get("n_local", 0)),
            "evidence": top * (0.5 + 0.5 * support) * (1.0 + inst)}


def risk_coverage(conf, correct):
    o = np.argsort(-np.asarray(conf), kind="mergesort")
    c = np.asarray(correct)[o].astype(float)
    n = len(c)
    return np.arange(1, n + 1) / n, 1 - np.cumsum(c) / np.arange(1, n + 1)


def aurc(conf, correct) -> float:
    """Area under the risk-coverage curve (lower is better)."""
    return float(np.mean(risk_coverage(conf, correct)[1]))


def binomial_upper(k: int, n: int, delta: float) -> float:
    """Clopper-Pearson upper confidence bound on an error rate with ``k`` errors among ``n``."""
    if n == 0:
        return 1.0
    return 1.0 if k >= n else float(stats.beta.ppf(1 - delta, k + 1, n - k))


def sgr_threshold(conf, correct, target_risk: float, delta: float) -> float:
    """Selection with guaranteed risk (Geifman and El-Yaniv, 2017): the most permissive confidence threshold
    whose selective risk is below ``target_risk`` with probability at least ``1 - delta``."""
    conf = np.asarray(conf, float)
    correct = np.asarray(correct, bool)
    m = len(conf)
    z = np.sort(conf)
    lo, hi = 0, m - 1
    k = int(math.ceil(math.log2(max(m, 2))))
    best = np.inf
    for _ in range(k):
        mid = (lo + hi) // 2
        theta = z[mid]
        acc = conf >= theta
        n_acc = int(acc.sum())
        err = int((~correct[acc]).sum())
        if binomial_upper(err, n_acc, delta / k) < target_risk:
            best = theta
            hi = mid
        else:
            lo = mid + 1
        if lo >= hi:
            break
    return best


def _nonconformity(scores: dict, s) -> float:
    mx = max(scores.values())
    return (mx - scores.get(s, -1e9)) / (abs(mx) + 1.0)


def conformal_threshold(cal_scores, cal_roots, alpha: float) -> float:
    q_scores = np.array([_nonconformity(F, r) for F, r in zip(cal_scores, cal_roots)])
    n = len(q_scores)
    return float(np.quantile(q_scores, min(1.0, math.ceil((n + 1) * (1 - alpha)) / n), method="higher"))


def conformal_set(scores: dict, q: float) -> set:
    mx = max(scores.values())
    return {s for s in scores if (mx - scores[s]) / (abs(mx) + 1.0) <= q}


def conformal_sets(cal_scores, cal_roots, test_scores, alpha: float) -> list:
    """Split-conformal candidate sets with marginal coverage ``1 - alpha``."""
    q = conformal_threshold(cal_scores, cal_roots, alpha)
    return [conformal_set(F, q) for F in test_scores]


def conformal_rank_sets(cal_scores, cal_roots, test_scores, alpha: float) -> list:
    """Rank-based conformal sets (top-k with k calibrated on the root ranks)."""
    def rk(F, s):
        o = sorted(F, key=lambda x: -F[x])
        return o.index(s) + 1 if s in o else len(o)
    r = np.array([rk(F, s) for F, s in zip(cal_scores, cal_roots)])
    n = len(r)
    k = int(np.quantile(r, min(1.0, math.ceil((n + 1) * (1 - alpha)) / n), method="higher"))
    return [set(sorted(F, key=lambda x: -F[x])[:k]) for F in test_scores]


class SelectiveDiagnoser:
    """Accept or abstain on diagnoses with a risk guarantee, and return conformal candidate sets on abstention.

    ``confidence`` selects the confidence function: ``"margin"`` (normalised margin of the fused score between the
    first two candidates), ``"top_score"`` or ``"evidence"`` (top score modulated by verification support and
    request-level votes).
    """

    def __init__(self, target_risk: float = 0.15, delta: float = 0.1, alpha: float = 0.1,
                 confidence: str = "margin"):
        if confidence not in ("margin", "top_score", "evidence"):
            raise ValueError(f"unknown confidence function {confidence!r}")
        self.target_risk, self.delta, self.alpha, self.confidence = target_risk, delta, alpha, confidence
        self.threshold = np.inf
        self.q = None

    def score(self, diagnosis) -> float:
        return float(confidence_features(diagnosis.scores, diagnosis.hypotheses)[self.confidence])

    def fit(self, diagnoses, roots) -> SelectiveDiagnoser:
        conf = [self.score(d) for d in diagnoses]
        correct = [d.ranking[0] == r for d, r in zip(diagnoses, roots)]
        self.threshold = sgr_threshold(conf, correct, self.target_risk, self.delta)
        self.q = conformal_threshold([d.scores for d in diagnoses], roots, self.alpha)
        return self

    def decide(self, diagnosis) -> dict:
        conf = self.score(diagnosis)
        accepted = bool(conf >= self.threshold)
        out = {"confidence": conf, "accepted": accepted, "diagnosis": diagnosis.ranking[0]}
        if not accepted and self.q is not None:
            cs = conformal_set(diagnosis.scores, self.q)
            out["candidate_set"] = sorted(cs, key=lambda s: -diagnosis.scores[s])
        return out
