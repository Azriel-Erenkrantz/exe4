"""End-to-end GRAPHIFY tests on the tiny package (collector+resolver+symbols)."""

from graphrl.graphify.analyzer import path_to_module


def test_expected_vertices(tiny_graph):
    ids = set(tiny_graph.nodes)
    assert "mod:pkg.alpha" in ids
    assert "cls:pkg.alpha.Engine" in ids
    assert "fn:pkg.alpha.helper" in ids
    assert "fn:pkg.alpha.Engine.run" in ids
    assert "fn:pkg.beta.use_engine" in ids


def test_call_edge_run_to_helper(tiny_graph):
    calls = {(e.source, e.target) for e in tiny_graph.edges if e.kind == "call"}
    assert ("fn:pkg.alpha.Engine.run", "fn:pkg.alpha.helper") in calls


def test_import_edge_beta_to_alpha(tiny_graph):
    imports = {(e.source, e.target) for e in tiny_graph.edges if e.kind == "import"}
    assert ("mod:pkg.beta", "mod:pkg.alpha") in imports


def test_cross_module_call_resolves(tiny_graph):
    calls = {(e.source, e.target) for e in tiny_graph.edges if e.kind == "call"}
    # use_engine calls Engine() (class) and helper() from alpha
    assert ("fn:pkg.beta.use_engine", "cls:pkg.alpha.Engine") in calls
    assert ("fn:pkg.beta.use_engine", "fn:pkg.alpha.helper") in calls


def test_contains_edges_present(tiny_graph):
    contains = {(e.source, e.target) for e in tiny_graph.edges if e.kind == "contains"}
    assert ("cls:pkg.alpha.Engine", "fn:pkg.alpha.Engine.run") in contains


def test_path_to_module(tmp_path):
    root = tmp_path
    file = tmp_path / "pkg" / "sub" / "mod.py"
    file.parent.mkdir(parents=True)
    file.write_text("", encoding="utf-8")
    assert path_to_module(file, root) == "pkg.sub.mod"
