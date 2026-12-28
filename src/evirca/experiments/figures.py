"""Figures of the experiment suite (requires the ``plots`` extra)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..selective import FEATURES, aurc, risk_coverage

COLORS = {"OB": "#4c72b0", "TT-D1": "#dd8452", "TT-D2": "#55a868", "ALL": "#8172b3"}
MODALITY_COLORS = {"metric": "#4c72b0", "trace": "#dd8452", "log": "#55a868"}
MAIN_METHODS = [("eps-Diagnosis", "ε-Diagnosis"), ("MicroRCA", "MicroRCA"), ("CIRCA", "CIRCA"),
                ("MicroRank", "MicroRank"), ("PDiagnose", "PDiagnose"), ("DC-Causal-RCA", "DC-Causal-RCA"),
                ("Nezha", "Nezha"), ("EviRCA", "EviRCA")]


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False})
    return plt


def architecture(out):
    plt = _plt()
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.axis("off")

    def box(x, y, w, h, txt, fc, fs=8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec="#333333",
                                    lw=0.8))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs)

    def arr(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, lw=0.9, color="#333333"))

    box(1, 38, 15, 8, "Metrics\n(1-min pod KPIs)", "#e8eef7", 7.2)
    box(1, 22, 15, 8, "Logs\n(statements,\ntrace/span ids)", "#e8eef7", 7.2)
    box(1, 6, 15, 8, "Traces\n(spans, call tree)", "#e8eef7", 7.2)
    box(22, 38, 19, 8, "Metric agent\nempirical null,\nBH-FDR control", "#fff4dc", 7.2)
    box(22, 22, 19, 8, "Log agent\nwindow-calibrated tests,\ncode-path transitions,\nlog-derived timing", "#fff4dc",
        6.6)
    box(22, 6, 19, 8, "Trace agent\nself time, latency,\nedge gaps", "#fff4dc", 7.2)
    for y in (42, 26, 10):
        arr(16.6, y, 21.4, y)
    box(46, 16, 14, 20, "Typed, time-\nstamped evidence\nitems with\nwitness requests", "#eaf6ea", 7.6)
    for y in (42, 26, 10):
        arr(41.6, y, 45.4, 26)
    box(65, 34, 17, 12, "Hypothesis agent\ntyped temporal\npropagation scoring", "#f3e8f7", 7.4)
    box(65, 4, 17, 12, "Verifier agent\nrequest-level origin,\ntrace-linked & counter-\nfactual tests", "#f3e8f7", 7)
    box(65, 19, 17, 11, "Dependency graph\n(caller -> callee)", "#eeeeee", 7.4)
    arr(60.6, 30, 64.4, 39)
    arr(60.6, 22, 64.4, 10)
    arr(73.5, 30.6, 73.5, 33.4)
    arr(73.5, 18.4, 73.5, 16.6)
    box(87, 14, 12.5, 22, "Arbiter\nranking +\nconfidence\n+ abstention\n(SGR) +\nconformal set\n+ evidence\nreport",
        "#fde7e7", 7.2)
    arr(82.6, 40, 86.4, 30)
    arr(82.6, 10, 86.4, 20)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def main_results(results, out, methods=MAIN_METHODS):
    plt = _plt()
    m = pd.read_csv(Path(results) / "main_table.csv")
    methods = [(k, lab) for k, lab in methods if k in set(m.method)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for ax, metric in zip(axes, ["AC@1", "AC@3"]):
        x = np.arange(len(methods))
        w = 0.26
        for i, g in enumerate(["OB", "TT-D1", "TT-D2"]):
            vals = []
            for k, _ in methods:
                v = m[(m.method == k) & (m.subset == g)][metric].values
                vals.append(v[0] if len(v) else np.nan)
            ax.bar(x + (i - 1) * w, vals, w, label=g, color=COLORS[g])
        ax.set_xticks(x)
        ax.set_xticklabels([lab for _, lab in methods], rotation=45, ha="right", fontsize=7.5)
        ax.set_title(metric)
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("accuracy")
    axes[0].legend(frameon=False, fontsize=7, ncol=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def case_study(evset, out, services, x_range=(-10, 80)):
    """Evidence timeline of one incident restricted to the given services."""
    plt = _plt()
    from matplotlib.patches import Patch
    keep = [e for e in evset.evidence if e.svc in services and e.etype != "traffic"]
    keep = sorted(keep, key=lambda e: (list(services).index(e.svc), e.lo))
    fig, ax = plt.subplots(figsize=(7.0, 0.28 * len(keep) + 0.9))
    labels = []
    for i, e in enumerate(keep):
        lo, hi = max(e.lo, x_range[0]), min(e.hi, x_range[1])
        ax.barh(i, hi - lo, left=lo, height=0.55, color=MODALITY_COLORS[e.modality], alpha=0.85)
        peer = f" - {e.peer}" if e.peer else ""
        labels.append(f"{e.svc}{peer}: {e.etype} / {e.feature[:24]} (z={e.strength:.1f})")
    ax.set_yticks(range(len(keep)))
    ax.set_yticklabels(labels, fontsize=6.6)
    ax.axvline(0, color="k", lw=0.8, ls="--")
    ax.text(0.8, -0.7, "alarm $t_0$", fontsize=7)
    ax.set_xlim(*x_range)
    ax.set_xlabel("onset interval relative to alarm time (s)")
    ax.invert_yaxis()
    ax.legend(handles=[Patch(color=c, label=k) for k, c in MODALITY_COLORS.items()], frameon=False, fontsize=7,
              loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return [(e.svc, e.peer, e.modality, e.etype, e.feature, round(e.strength, 1), round(e.lo, 1), round(e.hi, 1))
            for e in keep]


def risk_coverage_curves(results, out, seed: int = 0):
    plt = _plt()
    from sklearn.linear_model import LogisticRegression
    X = pd.read_csv(Path(results) / "confidence_features.csv")
    y = X["correct"].values.astype(bool)
    rng = np.random.default_rng(seed)
    parts = np.array_split(rng.permutation(len(y)), 5)
    learned = np.zeros(len(y))
    for f in range(5):
        te = parts[f]
        tr = np.concatenate([parts[j] for j in range(5) if j != f])
        lr = LogisticRegression(max_iter=2000).fit(X.iloc[tr][list(FEATURES)].values, y[tr])
        learned[te] = lr.predict_proba(X.iloc[te][list(FEATURES)].values)[:, 1]
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    curves = [("fused-score margin", X.margin.values, "-"), ("verification-modulated", X.evidence.values, "--"),
              ("top score", X.top_score.values, "-."), ("learned (5-fold)", learned, ":")]
    for name, c, st in curves:
        cov, risk = risk_coverage(c, y)
        ax.plot(cov, risk, st, label=f"{name} (AURC={aurc(c, y):.3f})")
    cov, risk = risk_coverage(y.astype(float), y)
    ax.plot(cov, risk, color="grey", lw=0.8, label=f"oracle (AURC={aurc(y.astype(float), y):.3f})")
    ax.set_xlabel("coverage")
    ax.set_ylabel("selective risk (top-1 error)")
    ax.legend(frameon=False, fontsize=6.3)
    ax.set_ylim(0, 0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def sensitivity(results, out):
    plt = _plt()
    s = pd.read_csv(Path(results) / "sensitivity.csv")
    s = s[s.subset == "ALL"]
    params = [("eps0", r"$\epsilon_0$"), ("gamma", r"$\gamma$"), ("H", "H (s)"), ("tol", r"$\tau$ (s)"),
              ("w_sym", r"$w_{sym}$"), ("inst_floor", r"$\rho$"), ("c_inst", r"$c$"), ("n0", r"$n_0$")]
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.4), sharey=True)
    for ax, (p, lab) in zip(axes.ravel(), params):
        x = s[s.param == p].sort_values("value")
        xs = ["inf" if v >= 1e8 else f"{v:g}" for v in x.value]
        ax.plot(range(len(x)), x["AC@1"], "o-", ms=3, label="AC@1")
        ax.plot(range(len(x)), x["AC@3"], "s--", ms=3, label="AC@3")
        ax.set_xticks(range(len(x)))
        ax.set_xticklabels(xs, fontsize=6.5)
        ax.set_title(lab, fontsize=8.5)
        ax.set_ylim(0.6, 1.0)
    axes[0, 0].legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def robustness(results, out):
    plt = _plt()
    r = pd.read_csv(Path(results) / "robustness.csv")
    r = r[r.temporal]
    g = pd.read_csv(Path(results) / "graph_perturbation.csv")
    g = g[g.subset == "ALL"]

    def get(v, grp="ALL", k="AC@1"):
        return float(r[(r.variant == v) & (r.subset == grp)][k].iloc[0])

    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.3))
    labs = ["full", "no traces", "no logs", "no metrics"]
    vs = ["EviRCA (full)", "traces unavailable", "logs unavailable", "metrics unavailable"]
    x = np.arange(4)
    groups = ["OB", "TT-D1", "TT-D2", "ALL"]
    w = 0.2
    for i, grp in enumerate(groups):
        axes[0].bar(x + (i - 1.5) * w, [get(v, grp) for v in vs], w, label=grp, color=COLORS[grp])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labs, rotation=30, ha="right", fontsize=7)
    axes[0].set_title("(a) modality availability", fontsize=8)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("AC@1")
    fr = [1.0, 0.5, 0.2]
    vv = ["EviRCA (full)", "50% traces sampled", "20% traces sampled"]
    for grp, mk in [("OB", "o-"), ("TT-D1", "s-"), ("TT-D2", "d-"), ("ALL", "^-")]:
        axes[1].plot(fr, [get(v, grp) for v in vv], mk, ms=3.5, label=grp, color=COLORS[grp])
    axes[1].set_xlabel("trace sampling rate", fontsize=7)
    axes[1].set_title("(b) trace sampling", fontsize=8)
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(frameon=False, fontsize=5.5)
    axes[1].invert_xaxis()
    sh = [-30, 0, 30, 60]
    vv = ["alarm time -30 s", "EviRCA (full)", "alarm time +30 s", "alarm time +60 s"]
    axes[2].plot(sh, [get(v) for v in vv], "o-", ms=3.5, label="AC@1")
    axes[2].plot(sh, [get(v, k="AC@3") for v in vv], "s--", ms=3.5, label="AC@3")
    axes[2].set_xlabel("alarm-time shift (s)", fontsize=7)
    axes[2].set_title("(c) alarm misalignment", fontsize=8)
    axes[2].set_ylim(0, 1.05)
    axes[2].legend(frameon=False, fontsize=6)
    for mode, mk in [("drop", "o-"), ("add", "s--")]:
        gg = g[g["mode"] == mode].groupby("frac")["AC@1"].mean()
        axes[3].plot([0] + list(gg.index), [get("EviRCA (full)")] + list(gg.values), mk, ms=3.5, label=f"{mode} edges")
    axes[3].set_xlabel("fraction of perturbed edges", fontsize=7)
    axes[3].set_title("(d) graph errors", fontsize=8)
    axes[3].set_ylim(0, 1.05)
    axes[3].legend(frameon=False, fontsize=6)
    for ax in axes:
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def run(results, out_dir, dataset=None, case: str | None = None, case_services=None, log=print) -> list:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    made = []
    jobs = [("fig1_architecture.png", lambda p: architecture(p)),
            ("fig2_main_results.png", lambda p: main_results(results, p)),
            ("fig4_risk_coverage.png", lambda p: risk_coverage_curves(results, p)),
            ("fig5_sensitivity.png", lambda p: sensitivity(results, p)),
            ("fig6_robustness.png", lambda p: robustness(results, p))]
    if dataset is not None and case:
        from ..runner import load_evidence
        from .common import evidence_path
        evsets = load_evidence(evidence_path(results, "base"))
        jobs.append(("fig3_case_study.png", lambda p: case_study(evsets[case], p, case_services)))
    for name, fn in jobs:
        try:
            fn(out / name)
            made.append(out / name)
            log(f"wrote {out / name}")
        except FileNotFoundError as exc:
            log(f"skipped {name}: {exc}")
    return made
