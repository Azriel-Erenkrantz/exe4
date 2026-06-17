"""Tests for focal-neighbourhood computations."""

import numpy as np

from graphrl.env import neighborhood as nb


def test_community_incident_weights(synthetic_member_graph):
    mg = synthetic_member_graph
    weights = nb.community_incident_weights(mg.adjacency, mg.home, 1, 2)
    assert np.allclose(weights, [3.0, 1.0])


def test_intra_fraction(synthetic_member_graph):
    mg = synthetic_member_graph
    assert abs(nb.intra_fraction(mg.adjacency, mg.home, 1) - 0.75) < 1e-9


def test_intra_fraction_isolated_node_is_one():
    adjacency = np.zeros((3, 3))
    assert nb.intra_fraction(adjacency, np.array([0, 1, 2]), 0) == 1.0


def test_rank_neighbor_communities_excludes_own(synthetic_member_graph):
    mg = synthetic_member_graph
    ranked = nb.rank_neighbor_communities(mg.adjacency, mg.home, 1, 2)
    assert ranked == [(1, 1.0)]
