"""Tests for fast degree centrality and slow betweenness centrality."""

import numpy as np

from graphrl.metrics.centrality import (
    betweenness_centrality,
    degree_centrality,
    weighted_degree,
)


def test_weighted_degree(synthetic_member_graph):
    expected = np.array([3, 4, 5, 4], dtype=float)
    assert np.allclose(weighted_degree(synthetic_member_graph.adjacency), expected)


def test_degree_centrality_normalised(synthetic_member_graph):
    dc = degree_centrality(synthetic_member_graph.adjacency)
    assert dc.max() == 1.0
    assert np.allclose(dc, np.array([3, 4, 5, 4]) / 5)


def test_degree_centrality_empty():
    assert np.all(degree_centrality(np.zeros((3, 3))) == 0.0)


def test_betweenness_middle_nodes_dominate(synthetic_member_graph):
    bc = betweenness_centrality(synthetic_member_graph.adjacency)
    # Path 0-1-2-3: endpoints have zero betweenness, middle nodes positive.
    assert bc[0] == 0.0
    assert bc[3] == 0.0
    assert bc[1] > 0.0
    assert bc[2] > 0.0
