"""Tests for the CodeGraph data model (serialisation + NetworkX projection)."""

from graphrl.graphify.models import CodeGraph, Edge, Node


def _graph() -> CodeGraph:
    graph = CodeGraph(meta={"k": "v"})
    graph.add_node(Node("fn:a", "function", "a", "m.a", "m", "m.py", 1, 3, 2))
    graph.add_node(Node("fn:b", "function", "b", "m.b", "m", "m.py", 5, 4, 1))
    graph.add_edge(Edge("fn:a", "fn:b", "call", 2.0))
    graph.add_edge(Edge("fn:a", "fn:b", "call", 1.0))
    return graph


def test_round_trip_to_from_dict():
    graph = _graph()
    restored = CodeGraph.from_dict(graph.to_dict())
    assert set(restored.nodes) == {"fn:a", "fn:b"}
    assert len(restored.edges) == 2
    assert restored.meta == {"k": "v"}


def test_save_and_load(tmp_path):
    path = tmp_path / "g.json"
    _graph().save(path)
    loaded = CodeGraph.load(path)
    assert loaded.nodes["fn:a"].loc == 3


def test_to_networkx_sums_parallel_edge_weights():
    nx_graph = _graph().to_networkx()
    assert nx_graph.number_of_edges() == 1
    assert nx_graph["fn:a"]["fn:b"]["weight"] == 3.0


def test_node_as_dict_contains_fields():
    node = Node("fn:a", "function", "a", "m.a", "m", "m.py")
    assert node.as_dict()["qualname"] == "m.a"
