"""Tests for the Obsidian note + vault export."""

from graphrl.graphify.models import Node
from graphrl.obsidian.note import render_note
from graphrl.obsidian.vault import VaultExporter, _safe


def test_render_note_frontmatter_and_wikilinks():
    node = Node("fn:a", "function", "a", "m.a", "m", "m.py", 1, 3, 2)
    text = render_note(node, "m", [("fn:b", "call", 2.0)], {"fn:a": "m.a", "fn:b": "m.b"})
    assert text.startswith("---")
    assert 'community: "m"' in text
    assert "## Calls" in text
    assert "[[m.b]]" in text


def test_render_note_leaf_marker():
    node = Node("fn:a", "function", "a", "m.a", "m", "m.py")
    assert "Leaf node" in render_note(node, "m", [], {"fn:a": "m.a"})


def test_export_full_vault(tiny_graph, tmp_path):
    exporter = VaultExporter(tiny_graph)
    partition = {nid: n.module for nid, n in tiny_graph.nodes.items()}
    stats = exporter.export(partition, tmp_path / "v")
    assert stats["notes"] == len(tiny_graph.nodes)
    assert (tmp_path / "v" / "_Overview.md").exists()
    assert list((tmp_path / "v").rglob("*.md"))


def test_export_filtered_members_only(tiny_graph, tmp_path):
    exporter = VaultExporter(tiny_graph)
    partition = dict.fromkeys(tiny_graph.nodes, "cluster")
    stats = exporter.export(
        partition, tmp_path / "m",
        include_kinds=("function", "class"), include_edge_kinds=("call",),
    )
    assert stats["notes"] < len(tiny_graph.nodes)


def test_safe_sanitises_illegal_chars():
    assert _safe("a/b:c") == "a_b_c"
