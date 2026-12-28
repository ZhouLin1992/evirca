"""Re-implemented root cause analysis baselines with a common interface ``method(F, G, entry) -> scores``."""
from __future__ import annotations

import warnings

from .features import BASELINE_METRICS, baseline_features
from .graph_based import circa, microrca, pc_pagerank
from .multimodal import pdiagnose
from .statistical import baro, eps_diagnosis, mm_baro, nsigma
from .trace_based import microrank, tracerca

BASELINES = {
    "NSigma": nsigma,
    "BARO": baro,
    "eps-Diagnosis": eps_diagnosis,
    "MicroRCA": microrca,
    "CIRCA": circa,
    "PC-PageRank": pc_pagerank,
    "MicroRank": microrank,
    "TraceRCA": tracerca,
    "PDiagnose": pdiagnose,
    "MM-BARO": mm_baro,
}


def run_baselines(ctx, graph, entry: str, methods=None) -> dict:
    """Scores of the selected baselines (default: all) for one incident context."""
    F = baseline_features(ctx)
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in (methods or BASELINES):
            out[name] = BASELINES[name](F, graph, entry)
    return out


__all__ = ["BASELINES", "BASELINE_METRICS", "baseline_features", "run_baselines"]
