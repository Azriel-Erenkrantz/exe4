"""Classical community-detection baselines (the modularity ceiling).

Louvain and greedy modularity give a strong, well-understood upper bound on
achievable modularity. The report compares the PPO agent against them to show
what fraction of the available headroom a *learned* policy captures.
"""

from __future__ import annotations

import networkx as nx
import numpy as np

from graphrl.metrics.partition import MemberGraph


def member_to_nx(member_graph: MemberGraph) -> nx.Graph:
    """Undirected weighted NetworkX graph from the member adjacency matrix."""
    graph = nx.Graph()
    graph.add_nodes_from(range(member_graph.n))
    rows, cols = np.triu_indices(member_graph.n, k=1)
    adjacency = member_graph.adjacency
    for i, j in zip(rows.tolist(), cols.tolist(), strict=True):
        if adjacency[i, j] > 0:
            graph.add_edge(i, j, weight=float(adjacency[i, j]))
    return graph


def _communities_to_partition(communities: list, n: int) -> np.ndarray:
    """Convert a list-of-sets community structure to a label array."""
    partition = np.zeros(n, dtype=np.int64)
    for label, members in enumerate(communities):
        for node in members:
            partition[node] = label
    return partition


def louvain_partition(member_graph: MemberGraph, seed: int = 7) -> np.ndarray:
    """Louvain community partition as an integer label array."""
    graph = member_to_nx(member_graph)
    communities = nx.community.louvain_communities(graph, weight="weight", seed=seed)
    return _communities_to_partition(communities, member_graph.n)


def greedy_partition(member_graph: MemberGraph) -> np.ndarray:
    """Clauset-Newman-Moore greedy modularity partition."""
    graph = member_to_nx(member_graph)
    communities = nx.community.greedy_modularity_communities(graph, weight="weight")
    return _communities_to_partition(communities, member_graph.n)
