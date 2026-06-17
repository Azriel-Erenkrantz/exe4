"""Centrality measures, split by cost.

The assignment is explicit: only *cheap* metrics may enter the agent's per-step
state vector. ``degree_centrality`` is O(E) and recomputed every MDP step;
``betweenness_centrality`` is O(V·E) and is computed **only** at episode start
and end for the report — never inside the hot loop.
"""

from __future__ import annotations

import networkx as nx
import numpy as np


def weighted_degree(adjacency: np.ndarray) -> np.ndarray:
    """Row-sum weighted degree of each node (fast)."""
    return adjacency.sum(axis=1)


def degree_centrality(adjacency: np.ndarray) -> np.ndarray:
    """Normalised weighted degree centrality in [0, 1] (fast, per-step safe).

    Each node's weighted degree divided by the maximum degree, so the busiest
    hub maps to 1.0. Constant-time-per-edge; safe to call every step.
    """
    degrees = weighted_degree(adjacency)
    peak = float(degrees.max()) if degrees.size else 0.0
    if peak <= 0.0:
        return np.zeros_like(degrees)
    return degrees / peak


def _to_nx(adjacency: np.ndarray) -> nx.Graph:
    """Build an undirected weighted NetworkX graph from an adjacency matrix."""
    graph = nx.Graph()
    graph.add_nodes_from(range(adjacency.shape[0]))
    rows, cols = np.triu_indices_from(adjacency, k=1)
    for i, j in zip(rows.tolist(), cols.tolist(), strict=True):
        weight = float(adjacency[i, j])
        if weight > 0.0:
            graph.add_edge(i, j, weight=weight)
    return graph


def betweenness_centrality(adjacency: np.ndarray) -> np.ndarray:
    """Betweenness centrality per node (SLOW — start/end measurement only).

    Edge weights are treated as *distances'* inverse: higher dependency weight
    means a shorter path, so we pass ``1/weight`` as the distance to NetworkX.
    """
    graph = _to_nx(adjacency)
    for _, _, data in graph.edges(data=True):
        data["distance"] = 1.0 / data["weight"]
    scores = nx.betweenness_centrality(graph, weight="distance", normalized=True)
    return np.array([scores.get(i, 0.0) for i in range(adjacency.shape[0])])
