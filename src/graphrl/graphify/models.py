"""Graph data model produced by GRAPHIFY.

A :class:`CodeGraph` is the single artefact every later stage consumes: the
Obsidian exporter renders it, the MDP environment partitions it, the metrics
layer scores it. Keeping one well-defined model (with stable JSON) avoids each
stage inventing its own ad-hoc dict shape.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import networkx as nx


@dataclass(slots=True)
class Node:
    """A code entity (vertex). ``module`` is the *home* module = initial community."""

    id: str
    kind: str
    name: str
    qualname: str
    module: str
    file: str
    lineno: int = 0
    loc: int = 1
    cyclomatic: int = 1

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dict of this node."""
        return asdict(self)


@dataclass(slots=True)
class Edge:
    """A directed, weighted dependency between two node ids."""

    source: str
    target: str
    kind: str
    weight: float = 1.0

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dict of this edge."""
        return asdict(self)


@dataclass(slots=True)
class CodeGraph:
    """Directed weighted graph G=(V,E) plus provenance metadata."""

    nodes: dict[str, Node] = field(default_factory=dict)
    edges: list[Edge] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def add_node(self, node: Node) -> None:
        """Insert a node (idempotent on id)."""
        self.nodes[node.id] = node

    def add_edge(self, edge: Edge) -> None:
        """Append an edge (callers are expected to dedupe/aggregate upstream)."""
        self.edges.append(edge)

    def to_dict(self) -> dict[str, Any]:
        """Serialise the whole graph to a plain dict."""
        return {
            "meta": self.meta,
            "nodes": [n.as_dict() for n in self.nodes.values()],
            "edges": [e.as_dict() for e in self.edges],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CodeGraph:
        """Rebuild a CodeGraph from :meth:`to_dict` output."""
        graph = cls(meta=data.get("meta", {}))
        for raw in data.get("nodes", []):
            graph.add_node(Node(**raw))
        for raw in data.get("edges", []):
            graph.add_edge(Edge(**raw))
        return graph

    def save(self, path: str | Path) -> None:
        """Write the graph to ``path`` as pretty JSON (creating parents)."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> CodeGraph:
        """Load a graph previously written by :meth:`save`."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

    def to_networkx(self) -> nx.DiGraph:
        """Project to a NetworkX DiGraph, summing parallel-edge weights.

        Parallel edges (e.g. two calls A→B) collapse into one edge whose weight
        is the sum — the form the metrics layer expects.
        """
        graph = nx.DiGraph()
        for node in self.nodes.values():
            graph.add_node(node.id, **node.as_dict())
        for edge in self.edges:
            if graph.has_edge(edge.source, edge.target):
                graph[edge.source][edge.target]["weight"] += edge.weight
            else:
                graph.add_edge(edge.source, edge.target, weight=edge.weight, kind=edge.kind)
        return graph
