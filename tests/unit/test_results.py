"""Tests for results assembly + improvement maths."""

import json

from graphrl.sdk.results import _improvements, assemble_results, save_results


def _m(q, coh, coup, cr, nm):
    return {"modularity": q, "cohesion": coh, "coupling": coup,
            "coupling_ratio": cr, "num_modules": nm}


def test_improvements_headroom():
    imp = _improvements(
        _m(0.5, 0.8, 40, 0.2, 5), _m(0.6, 0.9, 20, 0.1, 6), {"louvain": _m(0.7, 0.9, 10, 0.05, 7)}
    )
    assert abs(imp["modularity_delta"] - 0.1) < 1e-9
    assert imp["coupling_reduction"] == 20
    assert abs(imp["headroom_captured_pct"] - 50.0) < 1e-6


def test_assemble_and_save(tmp_path):
    rows = {
        "before": _m(0.5, 0.8, 40, 0.2, 5), "after": _m(0.6, 0.9, 20, 0.1, 6),
        "louvain": _m(0.7, 0.9, 10, 0.05, 7), "greedy": _m(0.68, 0.9, 12, 0.06, 7),
    }
    history = {"iteration": [1], "mean_return": [-1.0]}
    results = assemble_results(
        {"file_count": 3}, {"node_kinds": {"function": 2}, "edge_count": 1, "members": 2},
        rows, history, {"best_step": 1}, {"duplication": []}, {"source": {}},
        {"full": {}}, {"graph_before": "x.png"}, [],
    )
    path = save_results(results, tmp_path / "r.json")
    assert path.exists()
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded["metrics"]["before"]["modularity"] == 0.5
    assert loaded["training"]["iterations"] == 1
