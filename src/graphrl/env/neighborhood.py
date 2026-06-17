"""Focal-node neighbourhood computations (all O(n) — safe per MDP step).

The policy acts on one *focal* member at a time and chooses which neighbouring
module to join. These helpers compute the per-community incident weight that
both the observation builder and the action layer rely on, so the ranking is
computed once and never drifts between the two.
"""

from __future__ import annotations

import numpy as np


def community_incident_weights(
    adjacency: np.ndarray, partition: np.ndarray, focal: int, num_comms: int
) -> np.ndarray:
    """Total edge weight from ``focal`` into each community 0..num_comms-1."""
    weights = np.zeros(num_comms, dtype=np.float64)
    np.add.at(weights, partition, adjacency[focal])
    return weights


def intra_fraction(adjacency: np.ndarray, partition: np.ndarray, focal: int) -> float:
    """Share of ``focal``'s incident weight that stays inside its own module.

    Returns 1.0 for an isolated node (no dependencies → already 'well placed').
    This is the single most informative placement signal in the observation.
    """
    total = float(adjacency[focal].sum())
    if total <= 0.0:
        return 1.0
    same = float(adjacency[focal][partition == partition[focal]].sum())
    return same / total


def rank_neighbor_communities(
    adjacency: np.ndarray, partition: np.ndarray, focal: int, num_comms: int
) -> list[tuple[int, float]]:
    """Communities ``focal`` connects to (excluding its own), sorted by weight.

    Returns ``[(community_id, incident_weight), ...]`` strongest first — the
    candidate destinations for the JOIN actions.
    """
    weights = community_incident_weights(adjacency, partition, focal, num_comms)
    own = int(partition[focal])
    order = np.argsort(weights)[::-1]
    return [(int(c), float(weights[c])) for c in order if weights[c] > 0.0 and c != own]
