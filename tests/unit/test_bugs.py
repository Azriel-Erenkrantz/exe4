"""Tests for the architectural-smell detectors."""

from graphrl.graphify.models import CodeGraph, Node
from graphrl.metrics.centrality import betweenness_centrality
from graphrl.sdk import bugs


def _dup_graph() -> CodeGraph:
    graph = CodeGraph()
    for name in ("search", "search_async", "browse", "browse_async", "solo"):
        graph.add_node(Node(f"fn:m.{name}", "function", name, f"m.{name}", "m", "m.py"))
    return graph


def test_detect_duplication_finds_twins():
    findings = bugs.detect_duplication(_dup_graph())
    assert findings
    assert findings[0]["twin_count"] == 2
    assert "search" in findings[0]["examples"]


def test_detect_duplication_none():
    graph = CodeGraph()
    graph.add_node(Node("fn:m.a", "function", "a", "m.a", "m", "m.py"))
    assert bugs.detect_duplication(graph) == []


def test_detect_bottlenecks(synthetic_member_graph):
    bc = betweenness_centrality(synthetic_member_graph.adjacency)
    found = bugs.detect_bottlenecks(synthetic_member_graph, bc, top_k=2)
    assert len(found) == 2
    assert "betweenness" in found[0]


def test_detect_god_modules(synthetic_member_graph):
    found = bugs.detect_god_modules(synthetic_member_graph, min_members=2)
    assert found and found[0]["members"] == 2


def test_detect_coupling_hotspots(synthetic_member_graph):
    found = bugs.detect_coupling_hotspots(synthetic_member_graph)
    assert found and found[0]["weight"] == 1.0


def test_detect_bugs_bundle(synthetic_member_graph):
    bc = betweenness_centrality(synthetic_member_graph.adjacency)
    report = bugs.detect_bugs(_dup_graph(), synthetic_member_graph, bc)
    assert set(report) == {"duplication", "bottlenecks", "god_modules", "coupling_hotspots"}
