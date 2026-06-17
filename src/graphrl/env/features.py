"""Vertex feature matrix X ∈ R^{|V|×D} for the MDP state.

Remodularization moves nodes between modules but never edits edges, so the
*structural* features (LOC, complexity, degree, degree-centrality) are constant
within an episode and computed once. Only the three *placement* features
(intra-fraction, community size, #neighbour-communities) change per step, and
each is O(n) — keeping the per-step state cheap exactly as the brief demands.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from graphrl.constants import NODE_CLASS
from graphrl.env.neighborhood import intra_fraction
from graphrl.metrics.centrality import degree_centrality, weighted_degree
from graphrl.metrics.partition import MemberGraph


def _log_norm(values: np.ndarray) -> np.ndarray:
    """Log1p then scale to [0, 1] by the max (robust to LOC/complexity skew)."""
    logged = np.log1p(values)
    peak = float(logged.max()) if logged.size else 0.0
    return logged / peak if peak > 0 else logged


@dataclass(slots=True)
class StaticFeatures:
    """Per-episode-constant feature columns (edges are immutable in an episode)."""

    loc_norm: np.ndarray
    cyclo_norm: np.ndarray
    degree_cent: np.ndarray
    wdeg_norm: np.ndarray
    is_class: np.ndarray

    @classmethod
    def build(cls, member_graph: MemberGraph) -> StaticFeatures:
        """Precompute the static columns from the member graph."""
        wdeg = weighted_degree(member_graph.adjacency)
        peak = float(wdeg.max()) if wdeg.size else 0.0
        return cls(
            loc_norm=_log_norm(member_graph.loc),
            cyclo_norm=_log_norm(member_graph.cyclomatic),
            degree_cent=degree_centrality(member_graph.adjacency),
            wdeg_norm=wdeg / peak if peak > 0 else wdeg,
            is_class=np.array([1.0 if k == NODE_CLASS else 0.0 for k in member_graph.kinds]),
        )


def focal_dynamic(
    adjacency: np.ndarray, partition: np.ndarray, num_comms: int, focal: int, n: int
) -> tuple[float, float, float]:
    """Return the three partition-dependent features for one focal node."""
    own = partition[focal]
    comm_size = float(np.count_nonzero(partition == own)) / n
    touched = np.unique(partition[adjacency[focal] > 0])
    nbr_comms = float(touched.size) / n
    return intra_fraction(adjacency, partition, focal), comm_size, nbr_comms


def focal_feature_row(
    static: StaticFeatures, dynamic: tuple[float, float, float], focal: int
) -> np.ndarray:
    """Assemble the D-dim feature row for ``focal`` in FEATURE_COLUMNS order."""
    intra, comm_size, nbr_comms = dynamic
    return np.array(
        [
            static.loc_norm[focal], static.cyclo_norm[focal],
            static.degree_cent[focal], static.wdeg_norm[focal],
            static.is_class[focal], intra, comm_size, nbr_comms,
        ],
        dtype=np.float32,
    )


def feature_matrix(
    static: StaticFeatures, adjacency: np.ndarray, partition: np.ndarray, num_comms: int
) -> np.ndarray:
    """Build the full X ∈ R^{|V|×D} (used for reporting / inspection)."""
    n = partition.size
    rows = [
        focal_feature_row(static, focal_dynamic(adjacency, partition, num_comms, i, n), i)
        for i in range(n)
    ]
    return np.vstack(rows)
