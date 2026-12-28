import pytest

pytest.importorskip("torch")
pytest.importorskip("causallearn")

from evirca.baselines.dc_causal import DCCausalConfig, DCCausalRCA, metric_day  # noqa: E402
from evirca.synthetic import SyntheticSystem  # noqa: E402


def test_dc_causal_runs_on_synthetic_metrics():
    sim = SyntheticSystem()
    t0 = 1.7e9
    roots = ["orders", "payment", "catalog", "users"]
    faults = [{"root": r, "type": "cpu_contention", "t0": t0 + 3600 * (k + 2)} for k, r in enumerate(roots)]
    frames = {s: df.rename(columns={"timestamp": "TimeStamp"})
              for s, df in sim.metrics(t0, t0 + 7 * 3600, faults).items()}
    metrics = tuple(c for c in frames["frontend"].columns if c != "TimeStamp")
    cfg = DCCausalConfig(metrics=metrics, folds=2,
                         epochs={"pretrain": (1, 1), "contrastive": (1, 1), "joint": (1, 1)})
    fault_list = [{"id": f"f{k}", "t0": f["t0"], "root": f["root"], "ftype": f["type"], "day": "d1"}
                  for k, f in enumerate(faults)]
    day = metric_day(frames, fault_list, "d1", "synthetic", cfg)
    df = DCCausalRCA(cfg, log=lambda msg: None).run([day], sim.graph)
    assert len(df) == len(faults)
    assert df["rank"].between(1, len(sim.services)).all()
