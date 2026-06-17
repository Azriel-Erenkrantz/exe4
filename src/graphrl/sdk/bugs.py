"""Static architectural-smell detection for the bug report.

The brief wants ≥2 structural bugs the reverse-engineering surfaced. Rather than
assert them, we *detect* them from the graph: copy-paste sync/async twins (DRY
violation), betweenness bottlenecks (single points of coupling), god-modules
(low-cohesion grab-bags) and the heaviest cross-module coupling pairs. Each
finding is concrete and traceable to a node/module.
"""

from __future__ import annotations

import numpy as np

from graphrl.graphify.models import CodeGraph
from graphrl.metrics.partition import MemberGraph


def detect_duplication(graph: CodeGraph) -> list[dict]:
    """Find ``f`` / ``f_async`` twin pairs in the same module (copy-paste risk)."""
    by_module: dict[str, set[str]] = {}
    for node in graph.nodes.values():
        if node.kind == "function":
            by_module.setdefault(node.module, set()).add(node.name)
    findings: list[dict] = []
    for module, names in by_module.items():
        pairs = sorted(n for n in names if f"{n}_async" in names)
        if pairs:
            findings.append({"module": module, "twin_count": len(pairs), "examples": pairs[:5]})
    return sorted(findings, key=lambda f: -f["twin_count"])


def detect_bottlenecks(
    member_graph: MemberGraph, betweenness: np.ndarray, top_k: int = 6
) -> list[dict]:
    """Rank nodes whose betweenness marks them as coupling bottlenecks."""
    threshold = float(betweenness.mean() + 2.0 * betweenness.std())
    order = np.argsort(betweenness)[::-1][:top_k]
    return [
        {
            "node": member_graph.ids[i].split(":", 1)[-1],
            "betweenness": round(float(betweenness[i]), 4),
            "is_outlier": bool(betweenness[i] >= threshold),
        }
        for i in order
    ]


def detect_god_modules(member_graph: MemberGraph, min_members: int = 12) -> list[dict]:
    """Modules holding an outsized number of members (mixed responsibilities)."""
    counts: dict[str, int] = {}
    for i in range(member_graph.n):
        module = member_graph.home_names[int(member_graph.home[i])]
        counts[module] = counts.get(module, 0) + 1
    flagged = [{"module": m, "members": c} for m, c in counts.items() if c >= min_members]
    return sorted(flagged, key=lambda f: -f["members"])


def detect_coupling_hotspots(member_graph: MemberGraph, top_k: int = 5) -> list[dict]:
    """Heaviest cross-module edge-weight pairs (where coupling concentrates)."""
    home = member_graph.home
    names = member_graph.home_names
    pair_weight: dict[tuple[int, int], float] = {}
    rows, cols = np.nonzero(np.triu(member_graph.adjacency, k=1))
    for i, j in zip(rows.tolist(), cols.tolist(), strict=True):
        a, b = int(home[i]), int(home[j])
        if a != b:
            key = (min(a, b), max(a, b))
            pair_weight[key] = pair_weight.get(key, 0.0) + float(member_graph.adjacency[i, j])
    ranked = sorted(pair_weight.items(), key=lambda kv: -kv[1])[:top_k]
    return [
        {"modules": [names[a].split(".")[-1], names[b].split(".")[-1]], "weight": round(w, 2)}
        for (a, b), w in ranked
    ]


def detect_bugs(graph: CodeGraph, member_graph: MemberGraph, betweenness: np.ndarray) -> dict:
    """Bundle all smell detectors into one report structure."""
    return {
        "duplication": detect_duplication(graph),
        "bottlenecks": detect_bottlenecks(member_graph, betweenness),
        "god_modules": detect_god_modules(member_graph),
        "coupling_hotspots": detect_coupling_hotspots(member_graph),
    }
