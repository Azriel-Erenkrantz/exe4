"""Policy observation vector for the focal-node MDP.

The agent never sees the whole |V|-sized graph (which would fix the input
dimension and forbid split/merge). Instead it sees a *fixed-width* egocentric
view of one focal member: its feature row, four global architecture scalars,
and the top-K neighbouring modules it could join. This is what lets a single
small MLP operate on a graph whose module count changes every step.
"""

from __future__ import annotations

import numpy as np

from graphrl.constants import FEATURE_DIM
from graphrl.env.features import StaticFeatures, focal_dynamic, focal_feature_row

# Number of candidate destination modules exposed to the policy each step.
NEIGHBOR_SLOTS = 3
# Three scalars per neighbour slot: relative weight, size, presence flag.
_SLOT_WIDTH = 3
_GLOBAL_WIDTH = 4
OBS_DIM = FEATURE_DIM + _GLOBAL_WIDTH + NEIGHBOR_SLOTS * _SLOT_WIDTH


def build_observation(
    static: StaticFeatures,
    adjacency: np.ndarray,
    partition: np.ndarray,
    num_comms: int,
    focal: int,
    metrics: dict[str, float],
    ranked: list[tuple[int, float]],
) -> np.ndarray:
    """Concatenate focal features + global metrics + neighbour-module context."""
    n = partition.size
    dynamic = focal_dynamic(adjacency, partition, num_comms, focal, n)
    row = focal_feature_row(static, dynamic, focal)

    global_vec = np.array(
        [
            metrics["modularity"],
            metrics["cohesion"],
            metrics["coupling_ratio"],
            num_comms / n,
        ],
        dtype=np.float32,
    )

    total_incident = float(adjacency[focal].sum()) or 1.0
    slots = np.zeros(NEIGHBOR_SLOTS * _SLOT_WIDTH, dtype=np.float32)
    for slot, (comm, weight) in enumerate(ranked[:NEIGHBOR_SLOTS]):
        base = slot * _SLOT_WIDTH
        slots[base] = weight / total_incident
        slots[base + 1] = float(np.count_nonzero(partition == comm)) / n
        slots[base + 2] = 1.0

    return np.concatenate([row, global_vec, slots]).astype(np.float32)
