"""Architecture quality metrics over a weighted graph + partition.

Three deliberately *non-redundant* signals (edges are fixed during an episode,
so naive intra/total cohesion would just be 1 − coupling_ratio):

* **modularity** — Newman Q with the degree null model; penalises both the
  one-giant-module and all-singletons extremes. Primary objective.
* **cohesion** — size-normalised intra-community *density*; rewards small,
  internally well-connected modules (a giant module has low density).
* **coupling** — weight of edges crossing module boundaries; lower is better.
"""

from __future__ import annotations

import numpy as np

from graphrl.constants import EPS


def modularity(adjacency: np.ndarray, partition: np.ndarray) -> float:
    """Newman modularity Q for a weighted, undirected graph."""
    two_m = float(adjacency.sum())
    if two_m <= EPS:
        return 0.0
    degrees = adjacency.sum(axis=1)
    same = partition.reshape(-1, 1) == partition.reshape(1, -1)
    intra_adj = float((adjacency * same).sum())
    expected = float((np.outer(degrees, degrees) * same).sum())
    return intra_adj / two_m - expected / (two_m * two_m)


def _intra_inter(adjacency: np.ndarray, partition: np.ndarray) -> tuple[float, float]:
    """Return (intra, inter) undirected edge weight for the partition."""
    same = partition.reshape(-1, 1) == partition.reshape(1, -1)
    np.fill_diagonal(same, False)
    total = float(adjacency.sum())  # symmetric → counts each edge twice
    intra = float(adjacency[same].sum())
    return intra / 2.0, (total - intra) / 2.0


def cohesion(adjacency: np.ndarray, partition: np.ndarray) -> float:
    """Size-weighted mean *internal-edge ratio* per module (classic cohesion).

    For a module, the share of its incident edge weight that stays inside it.
    High when modules are internally connected and externally sparse — so it
    rises together with modularity and coupling reduction rather than fighting
    them. Isolated (degree-0) modules are skipped.
    """
    numerator = 0.0
    denominator = 0.0
    for comm in np.unique(partition):
        idx = np.flatnonzero(partition == comm)
        incident = float(adjacency[idx].sum())  # internal counted twice, external once
        if incident <= EPS:
            continue
        internal_double = float(adjacency[np.ix_(idx, idx)].sum())
        numerator += idx.size * (internal_double / incident)
        denominator += idx.size
    return numerator / denominator if denominator > 0 else 0.0


def coupling(adjacency: np.ndarray, partition: np.ndarray) -> float:
    """Absolute weight of inter-module (boundary-crossing) edges (lower better)."""
    _, inter = _intra_inter(adjacency, partition)
    return inter


def coupling_ratio(adjacency: np.ndarray, partition: np.ndarray) -> float:
    """Inter-module edge weight as a fraction of total weight, in [0, 1]."""
    intra, inter = _intra_inter(adjacency, partition)
    total = intra + inter
    return inter / total if total > EPS else 0.0


def num_modules(partition: np.ndarray) -> int:
    """Number of non-empty communities in the partition."""
    return int(np.unique(partition).size)


def summarize(adjacency: np.ndarray, partition: np.ndarray) -> dict[str, float]:
    """Bundle all scalar metrics for logging/reporting."""
    return {
        "modularity": modularity(adjacency, partition),
        "cohesion": cohesion(adjacency, partition),
        "coupling": coupling(adjacency, partition),
        "coupling_ratio": coupling_ratio(adjacency, partition),
        "num_modules": float(num_modules(partition)),
    }
