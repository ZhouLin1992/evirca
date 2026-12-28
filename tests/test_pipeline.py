import json

from evirca import EviRCA, EviRCAConfig, evidence_report
from evirca.report import to_json, to_markdown
from evirca.runner import add_indicator_hits, reason_all


def test_synthetic_roots_are_ranked_first(dataset, evidence):
    df = reason_all(dataset, evidence)
    assert len(df) == len(dataset)
    assert (df["rank"] == 1).mean() >= 5 / 6


def test_inner_service_indicators(dataset, evidence):
    df = add_indicator_hits(reason_all(dataset, evidence, keep_diagnoses=True), dataset)
    with_label = df[df.ftype.isin(["cpu_contention", "network_delay"])]
    assert with_label.ais3.mean() >= 0.75


def test_evidence_items_are_typed_and_timed(evidence):
    es = next(iter(evidence.values()))
    assert es.evidence
    for e in es.evidence:
        assert e.modality in {"metric", "log", "trace"}
        assert e.lo <= e.hi
        assert 0.0 <= e.weight <= 1.0


def test_report_links_claims_to_evidence(dataset, evidence):
    cid = dataset.ids()[0]
    inc = dataset.incident(cid)
    G = dataset.graph(inc.system)
    d = EviRCA().reason(evidence[cid], G)
    rep = evidence_report(d, G, ground_truth={"root": inc.root_cause})
    assert rep["diagnosis"] == d.top
    assert rep["local_evidence"]
    for item in rep["propagated_symptoms"]:
        assert item["call_path"][-1] == d.top
    json.loads(to_json(rep))
    assert d.top in to_markdown(rep)


def test_diagnose_matches_two_stage_run(dataset, evidence):
    cid = dataset.ids()[1]
    inc = dataset.incident(cid)
    d = EviRCA().diagnose(inc, dataset.graph(inc.system), dataset.reference_for(inc))
    assert d.ranking == EviRCA().reason(evidence[cid], dataset.graph(inc.system)).ranking


def test_config_round_trip(tmp_path):
    cfg = EviRCAConfig().replace(hypothesis={"temporal": False}, arbiter={"top_k": 3})
    assert cfg.hypothesis.temporal is False and cfg.arbiter.top_k == 3
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(cfg.to_dict()))
    assert EviRCAConfig.load(path) == cfg


def test_ablation_changes_only_reasoning(dataset, evidence):
    base = reason_all(dataset, evidence)
    no_temporal = reason_all(dataset, evidence, EviRCAConfig().replace(hypothesis={"temporal": False}))
    assert list(base.id) == list(no_temporal.id)


def test_default_yaml_matches_built_in_defaults(dataset, evidence):
    from pathlib import Path

    cfg = EviRCAConfig.load(Path(__file__).resolve().parents[1] / "configs" / "default.yaml")
    a = reason_all(dataset, evidence, cfg)
    b = reason_all(dataset, evidence)
    assert a["rank"].tolist() == b["rank"].tolist()
