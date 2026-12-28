"""Faithfulness of evidence reports (sufficiency and comprehensiveness of the cited evidence) and running time."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..agents import Arbiter, HypothesisAgent
from ..config import EviRCAConfig
from .common import cached_evidence, write
from .main import efficiency_table


def _diagnose(hyp_agent, arbiter, evset, ev, graph):
    hyps = hyp_agent.score(ev, graph, evset.services, evset.tested_edges)
    ranking, _, _ = arbiter.decide(hyps, ev, graph, None)
    return ranking, hyps


def faithfulness_table(dataset, evsets, config: EviRCAConfig | None = None) -> pd.DataFrame:
    """A report is sufficient if the cited evidence alone reproduces the diagnosis and comprehensive if the
    diagnosis changes once the cited evidence is removed."""
    cfg = config or EviRCAConfig()
    ha, ar = HypothesisAgent(cfg.hypothesis), Arbiter(cfg.arbiter)
    rows = []
    for cid, es in evsets.items():
        G = dataset.graph(dataset.meta(cid).system)
        ev = es.evidence
        ranking, hyps = _diagnose(ha, ar, es, ev, G)
        top = ranking[0]
        cited = {eid for eid, _, _, gain in hyps[top]["explained"] if gain > 0}
        if not cited:
            continue
        r_suff, _ = _diagnose(ha, ar, es, [e for e in ev if e.eid in cited], G)
        r_comp, _ = _diagnose(ha, ar, es, [e for e in ev if e.eid not in cited], G)
        rows.append({"id": cid, "n_ev": len(ev), "n_cited": len(cited),
                     "n_local_cited": sum(1 for e in ev if (e.svc == top or e.peer == top) and e.eid in cited),
                     "sufficient": r_suff[0] == top, "comprehensive": r_comp[0] != top,
                     "n_modalities_cited": len({e.modality for e in ev if e.eid in cited})})
    return pd.DataFrame(rows)


def run(dataset, out_dir, log=print) -> dict:
    out = Path(out_dir)
    evsets = cached_evidence(dataset, out, "base", log=log)
    tables = {"faithfulness.csv": faithfulness_table(dataset, evsets),
              "efficiency.csv": efficiency_table(evsets, dataset)}
    for name, df in tables.items():
        write(df, out, name, log)
    return tables
