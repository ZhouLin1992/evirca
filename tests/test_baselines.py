import numpy as np

from evirca.baselines import BASELINES, baseline_features, run_baselines
from evirca.data import IncidentContext
from evirca.runner import baseline_ranks


def test_every_baseline_scores_services(dataset):
    cid = dataset.ids()[0]
    inc = dataset.incident(cid)
    G = dataset.graph(inc.system)
    ctx = IncidentContext(inc, G, dataset.reference_for(inc))
    out = run_baselines(ctx, G, dataset.entry(inc.system))
    assert set(out) == set(BASELINES)
    for scores in out.values():
        assert all(np.isfinite(v) for v in scores.values())


def test_features_split_pre_and_post(dataset):
    inc = dataset.incident(dataset.ids()[0])
    F = baseline_features(IncidentContext(inc, dataset.graph(inc.system)))
    assert F["met"] and F["ser"]
    assert F["bins_pre"].any() and (~F["bins_pre"]).any()


def test_baseline_ranks_are_reproducible(dataset):
    a = baseline_ranks(dataset, methods=["BARO", "MicroRank"])
    b = baseline_ranks(dataset, methods=["BARO", "MicroRank"])
    assert a["rank"].tolist() == b["rank"].tolist()
