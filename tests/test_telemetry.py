import pandas as pd

from evirca.telemetry import build_graph, prepare_spans


def _spans():
    rows = [("t1", "a", "-1", "gateway", "GET /", 0.000, 0.100),
            ("t1", "b", "a", "orders", "list", 0.010, 0.060),
            ("t1", "c", "b", "db", "query", 0.020, 0.050)]
    return prepare_spans(pd.DataFrame(rows, columns=["trace", "span", "parent", "svc", "op", "start", "end"]))


def test_exclusive_time_and_kind():
    sp = _spans().set_index("span")
    assert abs(sp.loc["a", "dur"] - 100.0) < 1e-6
    assert abs(sp.loc["a", "excl"] - 50.0) < 1e-6
    assert abs(sp.loc["b", "excl"] - 20.0) < 1e-6
    assert sp.loc["a", "psvc"] == "ROOT"
    assert sp.loc["b", "kind"] == "server"


def test_build_graph_caller_to_callee():
    G = build_graph([_spans()])
    assert G.has_edge("gateway", "orders") and G.has_edge("orders", "db")
    assert not G.has_edge("orders", "gateway")
