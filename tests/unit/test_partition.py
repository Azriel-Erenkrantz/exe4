"""Tests for the MemberGraph projection of a CodeGraph."""

import numpy as np

from graphrl.metrics.partition import MemberGraph


def test_members_exclude_module_nodes(tiny_graph):
    mg = MemberGraph.from_code_graph(tiny_graph)
    assert all(not nid.startswith("mod:") for nid in mg.ids)
    assert "fn:pkg.alpha.helper" in mg.ids
    assert "cls:pkg.alpha.Engine" in mg.ids


def test_adjacency_is_symmetric(tiny_member_graph):
    adjacency = tiny_member_graph.adjacency
    assert np.allclose(adjacency, adjacency.T)
    assert np.all(np.diag(adjacency) == 0)


def test_home_partition_matches_modules(tiny_member_graph):
    mg = tiny_member_graph
    # alpha members and beta members live in different home communities.
    alpha_idx = mg.index["fn:pkg.alpha.helper"]
    beta_idx = mg.index["fn:pkg.beta.use_engine"]
    assert mg.home[alpha_idx] != mg.home[beta_idx]


def test_feature_arrays_aligned(tiny_member_graph):
    mg = tiny_member_graph
    assert mg.loc.shape == (mg.n,)
    assert mg.cyclomatic.shape == (mg.n,)
    assert len(mg.kinds) == mg.n
