"""The *member graph* — the movable substrate the RL agent re-partitions.

GRAPHIFY emits module/class/function nodes. For remodularization only the
*members* (functions and classes) are movable; modules are community labels.
This module projects the CodeGraph onto a symmetric weighted adjacency over
members, with the home-module partition as the starting point.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from graphrl.constants import EDGE_CALL, EDGE_REFERENCE, NODE_CLASS, NODE_FUNCTION
from graphrl.graphify.models import CodeGraph

MOVABLE_KINDS = (NODE_FUNCTION, NODE_CLASS)
DEPENDENCY_KINDS = (EDGE_CALL, EDGE_REFERENCE)


@dataclass(slots=True)
class MemberGraph:
    """Static substrate: members, symmetric adjacency, and home partition."""

    ids: list[str]
    index: dict[str, int]
    adjacency: np.ndarray            # (n, n) symmetric, zero diagonal
    home: np.ndarray                 # (n,) int — initial community per member
    home_names: list[str]            # community-id → original module name
    loc: np.ndarray                  # (n,) float
    cyclomatic: np.ndarray           # (n,) float
    kinds: list[str]

    @property
    def n(self) -> int:
        """Number of movable members."""
        return len(self.ids)

    @classmethod
    def from_code_graph(
        cls, graph: CodeGraph, dependency_kinds: tuple[str, ...] = DEPENDENCY_KINDS
    ) -> MemberGraph:
        """Project a :class:`CodeGraph` onto its movable-member adjacency."""
        members = [n for n in graph.nodes.values() if n.kind in MOVABLE_KINDS]
        members.sort(key=lambda node: node.id)
        ids = [m.id for m in members]
        index = {nid: i for i, nid in enumerate(ids)}

        module_names = sorted({m.module for m in members})
        module_to_comm = {name: i for i, name in enumerate(module_names)}
        home = np.array([module_to_comm[m.module] for m in members], dtype=np.int64)

        n = len(ids)
        adjacency = np.zeros((n, n), dtype=np.float64)
        for edge in graph.edges:
            if edge.kind not in dependency_kinds:
                continue
            i, j = index.get(edge.source), index.get(edge.target)
            if i is None or j is None or i == j:
                continue
            adjacency[i, j] += edge.weight
            adjacency[j, i] += edge.weight  # symmetrise for undirected metrics

        return cls(
            ids=ids,
            index=index,
            adjacency=adjacency,
            home=home,
            home_names=module_names,
            loc=np.array([m.loc for m in members], dtype=np.float64),
            cyclomatic=np.array([m.cyclomatic for m in members], dtype=np.float64),
            kinds=[m.kind for m in members],
        )
