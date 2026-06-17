"""Render the member dependency graph coloured by module (Obsidian-style).

These figures stand in for the Obsidian Graph View screenshots the brief asks
for: nodes are functions/classes, edges are call/reference dependencies, colour
encodes the module/community. The *same* spring layout is reused for the before
and after renders, so the only thing that changes between them is the colouring
— making the agent's remodularization visually unmistakable.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402

from graphrl.metrics.partition import MemberGraph  # noqa: E402


def _build_nx(member_graph: MemberGraph) -> nx.Graph:
    """Undirected weighted NetworkX graph from the member adjacency."""
    graph = nx.Graph()
    graph.add_nodes_from(range(member_graph.n))
    rows, cols = np.triu_indices(member_graph.n, k=1)
    adjacency = member_graph.adjacency
    for i, j in zip(rows.tolist(), cols.tolist(), strict=True):
        if adjacency[i, j] > 0:
            graph.add_edge(i, j, weight=float(adjacency[i, j]))
    return graph


def compute_layout(member_graph: MemberGraph, seed: int = 7) -> dict[int, tuple[float, float]]:
    """Compute a reusable spring layout so before/after are comparable."""
    graph = _build_nx(member_graph)
    return nx.spring_layout(graph, seed=seed, k=0.30, iterations=80, weight="weight")


def draw_member_graph(
    member_graph: MemberGraph,
    partition: np.ndarray,
    out_path: str | Path,
    title: str,
    pos: dict[int, tuple[float, float]] | None = None,
) -> dict[int, tuple[float, float]]:
    """Draw the graph coloured by ``partition``; return the layout used."""
    graph = _build_nx(member_graph)
    pos = pos or compute_layout(member_graph)
    degrees = member_graph.adjacency.sum(axis=1)
    sizes = 30.0 + 220.0 * (degrees / degrees.max() if degrees.max() > 0 else degrees)

    fig, axis = plt.subplots(figsize=(11, 9))
    nx.draw_networkx_edges(graph, pos, ax=axis, alpha=0.18, width=0.6, edge_color="#666")
    nx.draw_networkx_nodes(
        graph, pos, ax=axis, node_size=sizes, node_color=partition,
        cmap="tab20", linewidths=0.3, edgecolors="white",
    )
    axis.set_title(
        f"{title}\n|V|={member_graph.n}  modules={int(np.unique(partition).size)}",
        fontsize=13,
    )
    axis.axis("off")
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return pos
