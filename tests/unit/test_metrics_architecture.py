"""Tests for modularity / cohesion / coupling against hand-computed values."""

import numpy as np

from graphrl.metrics import architecture as arch


def test_modularity_known_value(synthetic_member_graph):
    mg = synthetic_member_graph
    assert abs(arch.modularity(mg.adjacency, mg.home) - 0.3671875) < 1e-9


def test_modularity_empty_graph_is_zero():
    assert arch.modularity(np.zeros((3, 3)), np.array([0, 1, 2])) == 0.0


def test_cohesion_known_value(synthetic_member_graph):
    mg = synthetic_member_graph
    expected = (6 / 7 + 8 / 9) / 2
    assert abs(arch.cohesion(mg.adjacency, mg.home) - expected) < 1e-9


def test_coupling_counts_boundary_weight(synthetic_member_graph):
    mg = synthetic_member_graph
    assert arch.coupling(mg.adjacency, mg.home) == 1.0
    assert abs(arch.coupling_ratio(mg.adjacency, mg.home) - 0.125) < 1e-9


def test_single_community_has_zero_modularity(synthetic_member_graph):
    mg = synthetic_member_graph
    one = np.zeros(mg.n, dtype=np.int64)
    assert abs(arch.modularity(mg.adjacency, one)) < 1e-9
    assert abs(arch.cohesion(mg.adjacency, one) - 1.0) < 1e-9


def test_summarize_keys(synthetic_member_graph):
    mg = synthetic_member_graph
    summary = arch.summarize(mg.adjacency, mg.home)
    assert set(summary) == {"modularity", "cohesion", "coupling", "coupling_ratio", "num_modules"}
    assert summary["num_modules"] == 2.0
