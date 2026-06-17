"""Helpers mapping between integer partitions and human-readable names.

The env works with contiguous integer community labels; the vault and report
want module names. These pure functions translate between the two so neither
the SDK nor the exporter re-implements the mapping.
"""

from __future__ import annotations

import numpy as np

from graphrl.graphify.models import CodeGraph
from graphrl.metrics.partition import MemberGraph


def home_partition_names(graph: CodeGraph) -> dict[str, str]:
    """Every node → its home module name (the 'before' / full-vault grouping)."""
    return {nid: node.module for nid, node in graph.nodes.items()}


def member_home_names(member_graph: MemberGraph) -> dict[str, str]:
    """Member id → original module name (short) for the before member vault."""
    return {
        mid: member_graph.home_names[int(member_graph.home[i])].split(".")[-1]
        for i, mid in enumerate(member_graph.ids)
    }


def member_partition_names(
    member_graph: MemberGraph, partition: np.ndarray, prefix: str = "module"
) -> dict[str, str]:
    """Member id → ``f'{prefix}_NN'`` from an integer partition array."""
    return {
        mid: f"{prefix}_{int(comm):02d}"
        for mid, comm in zip(member_graph.ids, partition, strict=True)
    }
