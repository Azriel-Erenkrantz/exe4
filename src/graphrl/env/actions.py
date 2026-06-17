"""Discrete architectural-manipulation actions applied to one focal member.

The six actions cover the brief's required repertoire — *re-wire* (JOIN a
neighbouring module), *split* (ISOLATE into a fresh module) and *merge*
(fold the whole module into its strongest neighbour) — with a fixed action
dimension independent of graph size. Partition labels are re-canonicalised to a
contiguous 0..K-1 range after every change so downstream ``np.add.at`` indexing
by community stays valid.
"""

from __future__ import annotations

import numpy as np

# Action ids (stable; the policy head emits one of these).
STAY = 0
JOIN_1 = 1
JOIN_2 = 2
JOIN_3 = 3
ISOLATE = 4
MERGE = 5
NUM_ACTIONS = 6

ACTION_NAMES = {
    STAY: "stay",
    JOIN_1: "join_top1",
    JOIN_2: "join_top2",
    JOIN_3: "join_top3",
    ISOLATE: "split_isolate",
    MERGE: "merge_into_top",
}


def _canonicalize(partition: np.ndarray) -> tuple[np.ndarray, int]:
    """Relabel communities to a contiguous 0..K-1 range."""
    _, inverse = np.unique(partition, return_inverse=True)
    return inverse.astype(np.int64), int(inverse.max()) + 1 if inverse.size else 0


def apply_action(
    partition: np.ndarray,
    num_comms: int,
    focal: int,
    action: int,
    ranked: list[tuple[int, float]],
    max_modules: int,
) -> tuple[np.ndarray, int, bool]:
    """Apply ``action`` to ``focal``; return (new_partition, new_k, valid).

    ``valid`` is False when the action is structurally impossible (e.g. JOIN
    with too few neighbour modules, or ISOLATE past the module cap); the env
    charges a small invalid-action penalty and leaves the partition unchanged.
    """
    new = partition.copy()
    if action == STAY:
        return new, num_comms, True

    if action in (JOIN_1, JOIN_2, JOIN_3):
        rank = action - JOIN_1
        if rank >= len(ranked):
            return partition, num_comms, False
        new[focal] = ranked[rank][0]

    elif action == ISOLATE:
        if num_comms >= max_modules:
            return partition, num_comms, False
        new[focal] = num_comms  # fresh label; canonicalised below

    elif action == MERGE:
        if not ranked:
            return partition, num_comms, False
        own = partition[focal]
        new[new == own] = ranked[0][0]

    canon, new_k = _canonicalize(new)
    return canon, new_k, True
